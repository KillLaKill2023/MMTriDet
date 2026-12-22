import torch
import torch.nn as nn
import torch.nn.functional as F

class FineSubMatching(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.temperature = config['dsmax_temperature']
        self.W_f = config['fine_window_size']
        self.denser = config['denser']

        dim_f = config['block_dims'][0]
        self.fine_thr = config['thr']

        self.fine_proj = nn.Linear(dim_f, dim_f, bias=False)

        self.subpixel_mlp = nn.Sequential(
            nn.Linear(2 * dim_f, 2 * dim_f, bias=False),
            nn.ReLU(),
            nn.Linear(2 * dim_f, 4, bias=False)
        )

        self.affine_conf_thr = config.get('affine_conf_thr', 0.3)

        self.det_min = config.get('affine_det_min', 0.2)
        self.det_max = config.get('affine_det_max', 5.0)
        self.shear_max = config.get('affine_shear_max', 2.0)

    @staticmethod
    def _parse_hw(hw):
        if isinstance(hw, torch.Size):
            hw = tuple(hw)

        if torch.is_tensor(hw):
            hw = hw.detach().cpu().tolist()

        assert len(hw) >= 2, f"Invalid hw: {hw}"
        return float(hw[0]), float(hw[1])

    @staticmethod
    def _identity_affine(B, device, dtype):
        T = torch.eye(2, 3, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
        return T

    def forward(
        self,
        feat_f0_unfold,
        feat_f1_unfold,
        data,
        feats_src=None,
        feats_tgt=None,
        feats_needTrans=None,
        feats=None,
    ):
        if feats_src is None:
            feats_src = feats_needTrans

        if feats_tgt is None:
            feats_tgt = feats

        assert feats_src is not None, "feats_src should not be None."
        assert feats_tgt is not None, "feats_tgt should not be None."

        feat_f0 = self.fine_proj(feat_f0_unfold)
        feat_f1 = self.fine_proj(feat_f1_unfold)

        M = feat_f0.shape[0]
        B = data['bs']

        if M == 0:
            device = feats_src[0].device
            dtype = feats_src[0].dtype

            T_f = self._identity_affine(B, device=device, dtype=dtype)
            valid_T_f = torch.zeros(B, dtype=torch.bool, device=device)
            num_inliers_f = torch.zeros(B, dtype=torch.long, device=device)

            data.update({
                'T_f': T_f,
                'valid_T_f': valid_T_f,
                'num_inliers_f': num_inliers_f
            })

            return tuple(feats_src), tuple(feats_tgt)

        feat_f0 = feat_f0 / (feat_f0.shape[-1] ** 0.5)
        feat_f1 = feat_f1 / (feat_f1.shape[-1] ** 0.5)

        sim_matrix = torch.einsum(
            "nlc,nsc->nls",
            feat_f0,
            feat_f1
        ) / self.temperature

        conf_matrix_fine = (
            F.softmax(sim_matrix, dim=1) *
            F.softmax(sim_matrix, dim=2)
        )

        data.update({
            'conf_matrix_fine': conf_matrix_fine
        })

        self.get_fine_sub_match(
            conf_matrix_fine,
            feat_f0_unfold,
            feat_f1_unfold,
            data
        )

        T_f = data.get('T_f', None)
        outs_src_aligned = []
        outs_tgt = []

        hw_src_img = data['hw0_i']
        hw_tgt_img = data['hw1_i']

        for feat_src, feat_tgt in zip(feats_src, feats_tgt):
            if T_f is not None:
                feat_src_warped = self.warp_feat_by_T(
                    feat_src=feat_src,
                    T_img=T_f,
                    hw_src_img=hw_src_img,
                    hw_tgt_img=hw_tgt_img,
                    out_hw=feat_tgt.shape[-2:]
                )
            else:
                feat_src_warped = feat_src

            outs_src_aligned.append(feat_src_warped)
            outs_tgt.append(feat_tgt)

        return tuple(outs_src_aligned), tuple(outs_tgt)

    def warp_feat_by_T(
        self,
        feat_src,
        T_img,
        hw_src_img,
        hw_tgt_img=None,
        out_hw=None,
    ):

        if T_img is None:
            return feat_src

        if T_img.dim() == 2:
            T_img = T_img.unsqueeze(0)

        B, C, Hs, Ws = feat_src.shape
        device = feat_src.device
        dtype = feat_src.dtype

        T_img = T_img.to(device=device, dtype=dtype)

        if T_img.shape[0] == 1 and B > 1:
            T_img = T_img.repeat(B, 1, 1)

        assert T_img.shape[0] == B, \
            f"T_img batch mismatch: T_img={T_img.shape[0]}, feat={B}"

        H_src_img, W_src_img = self._parse_hw(hw_src_img)

        if hw_tgt_img is None:
            H_tgt_img, W_tgt_img = H_src_img, W_src_img
        else:
            H_tgt_img, W_tgt_img = self._parse_hw(hw_tgt_img)

        if out_hw is None:
            Ht, Wt = Hs, Ws
        else:
            Ht, Wt = int(out_hw[0]), int(out_hw[1])

        T = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(B, 1, 1)
        T[:, :2, :] = T_img
        T_inv = torch.linalg.inv(T)[:, :2, :]  # [B, 2, 3]

        ys = torch.arange(Ht, device=device, dtype=dtype)
        xs = torch.arange(Wt, device=device, dtype=dtype)

        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

        scale_x_t = W_tgt_img / float(Wt)
        scale_y_t = H_tgt_img / float(Ht)

        x_t_img = (grid_x + 0.5) * scale_x_t - 0.5
        y_t_img = (grid_y + 0.5) * scale_y_t - 0.5

        ones = torch.ones_like(x_t_img)

        tgt_img_grid = torch.stack(
            [x_t_img, y_t_img, ones],
            dim=-1
        )  # [Ht, Wt, 3]

        tgt_img_grid = tgt_img_grid.view(1, Ht * Wt, 3).repeat(B, 1, 1)

        src_img_grid = torch.einsum(
            'bij,bnj->bni',
            T_inv,
            tgt_img_grid
        )  # [B, Ht*Wt, 2]

        x_s_img = src_img_grid[..., 0]
        y_s_img = src_img_grid[..., 1]

        scale_x_s = W_src_img / float(Ws)
        scale_y_s = H_src_img / float(Hs)

        x_s_feat = (x_s_img + 0.5) / scale_x_s - 0.5
        y_s_feat = (y_s_img + 0.5) / scale_y_s - 0.5

        x_norm = 2.0 * (x_s_feat + 0.5) / float(Ws) - 1.0
        y_norm = 2.0 * (y_s_feat + 0.5) / float(Hs) - 1.0

        grid = torch.stack([x_norm, y_norm], dim=-1)
        grid = grid.view(B, Ht, Wt, 2)

        feat_warped = F.grid_sample(
            feat_src,
            grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )

        return feat_warped

    def get_fine_sub_match(
        self,
        conf_matrix_fine,
        feat_f0_unfold,
        feat_f1_unfold,
        data
    ):

        B = data['bs']
        device = conf_matrix_fine.device
        dtype = conf_matrix_fine.dtype
        W_f = self.W_f

        M = conf_matrix_fine.shape[0]

        T_f = self._identity_affine(B, device=device, dtype=dtype)
        valid_T_f = torch.zeros(B, dtype=torch.bool, device=device)
        num_inliers_f = torch.zeros(B, dtype=torch.long, device=device)

        if M == 0:
            data.update({
                'T_f': T_f,
                'valid_T_f': valid_T_f,
                'num_inliers_f': num_inliers_f
            })
            return {}
        with torch.no_grad():
            mask = conf_matrix_fine > self.fine_thr

            if mask.sum() == 0:
                data.update({
                    'T_f': T_f,
                    'valid_T_f': valid_T_f,
                    'num_inliers_f': num_inliers_f
                })
                return {}

            if not self.denser:
                mask = mask & (
                    conf_matrix_fine ==
                    conf_matrix_fine.amax(dim=(1, 2), keepdim=True)
                )
            else:
                mask = (
                    mask &
                    (conf_matrix_fine == conf_matrix_fine.max(dim=2, keepdim=True)[0]) &
                    (conf_matrix_fine == conf_matrix_fine.max(dim=1, keepdim=True)[0])
                )

            mask_v, all_j_ids = mask.max(dim=2)
            match_ids, i_ids = torch.where(mask_v)
            j_ids = all_j_ids[match_ids, i_ids]
            mconf = conf_matrix_fine[match_ids, i_ids, j_ids]

            if match_ids.numel() == 0:
                data.update({
                    'T_f': T_f,
                    'valid_T_f': valid_T_f,
                    'num_inliers_f': num_inliers_f
                })
                return {}

            b_ids_c = data['b_ids']  # [M_coarse]
            i_ids_c = data['i_ids']  # source coarse index
            j_ids_c = data['j_ids']  # target coarse index

            updated_b_ids = b_ids_c[match_ids]

            scale_f_c = data['hw0_f'][0] // data['hw0_c'][0]

            src_coarse_xy = torch.stack(
                [
                    i_ids_c % data['hw0_c'][1],
                    torch.div(i_ids_c, data['hw0_c'][1], rounding_mode='trunc')
                ],
                dim=1
            ).to(device=device, dtype=dtype)

            tgt_coarse_xy = torch.stack(
                [
                    j_ids_c % data['hw1_c'][1],
                    torch.div(j_ids_c, data['hw1_c'][1], rounding_mode='trunc')
                ],
                dim=1
            ).to(device=device, dtype=dtype)

            src_c_f = (src_coarse_xy + 0.5) * scale_f_c - 0.5
            tgt_c_f = (tgt_coarse_xy + 0.5) * scale_f_c - 0.5

            scale0 = torch.tensor(
                [
                    data['hw0_i'][1] / data['hw0_f'][1],
                    data['hw0_i'][0] / data['hw0_f'][0]
                ],
                device=device,
                dtype=dtype
            )

            scale1 = torch.tensor(
                [
                    data['hw1_i'][1] / data['hw1_f'][1],
                    data['hw1_i'][0] / data['hw1_f'][0]
                ],
                device=device,
                dtype=dtype
            )

            src_win_xy = torch.stack(
                [
                    i_ids % W_f,
                    torch.div(i_ids, W_f, rounding_mode='trunc')
                ],
                dim=1
            ).to(device=device, dtype=dtype)

            tgt_win_xy = torch.stack(
                [
                    j_ids % W_f,
                    torch.div(j_ids, W_f, rounding_mode='trunc')
                ],
                dim=1
            ).to(device=device, dtype=dtype)

        sub_ref = self.subpixel_mlp(
            torch.cat(
                [
                    feat_f0_unfold[match_ids, i_ids],
                    feat_f1_unfold[match_ids, j_ids]
                ],
                dim=-1
            )
        )

        sub_ref0, sub_ref1 = torch.chunk(sub_ref, 2, dim=-1)

        sub_ref0 = torch.tanh(sub_ref0) * 0.5
        sub_ref1 = torch.tanh(sub_ref1) * 0.5

        src_f_xy = (
            src_win_xy +
            src_c_f[match_ids] -
            (W_f // 2) +
            sub_ref0
        )

        tgt_f_xy = (
            tgt_win_xy +
            tgt_c_f[match_ids] -
            (W_f // 2) +
            sub_ref1
        )

        src_pts = (src_f_xy + 0.5) * scale0 - 0.5
        dst_pts = (tgt_f_xy + 0.5) * scale1 - 0.5

        weights = mconf
        src_bids = updated_b_ids

        def estimate_affine_robust(src, dst, w_pts, conf_thresh):
            mask = w_pts >= conf_thresh

            src_f = src[mask]
            dst_f = dst[mask]
            w_pts_f = w_pts[mask]

            if src_f.shape[0] < 3:
                return None

            ones = torch.ones(
                src_f.shape[0],
                1,
                device=src_f.device,
                dtype=src_f.dtype
            )

            src_h = torch.cat([src_f, ones], dim=1)  # [N, 3]

            W = w_pts_f.view(-1, 1)
            M_mat = src_h * W
            B_mat = dst_f * W

            try:
                M_pinv = torch.linalg.pinv(M_mat, rcond=1e-5)
                X = torch.matmul(M_pinv, B_mat)  # [3, 2]
                return X.T  # [2, 3]
            except Exception as e:
                if not self.training:
                    print(f"Affine pinv failed: {e}")
                return None

        fine_matches_per_image = []
        valid_affine_count = 0

        for b in range(B):
            mask_b = src_bids == b
            inlier_count = int(mask_b.sum().item())
            fine_matches_per_image.append(inlier_count)

            if inlier_count < 3:
                continue

            T_b = estimate_affine_robust(
                src_pts[mask_b],
                dst_pts[mask_b],
                weights[mask_b],
                conf_thresh=self.affine_conf_thr
            )

            if T_b is None:
                continue

            m00 = T_b[0, 0].item()
            m01 = T_b[0, 1].item()
            tx = T_b[0, 2].item()
            m10 = T_b[1, 0].item()
            m11 = T_b[1, 1].item()
            ty = T_b[1, 2].item()

            det = m00 * m11 - m01 * m10

            is_valid = (
                (self.det_min < det < self.det_max) and
                (abs(m01) < self.shear_max) and
                (abs(m10) < self.shear_max)
            )

            if is_valid:
                T_f[b] = T_b
                valid_T_f[b] = True
                num_inliers_f[b] = inlier_count
                valid_affine_count += 1
            else:
                if not self.training:
                    print(
                        f"[FineSubMatching] reject affine matrix. "
                        f"batch={b}, det={det:.4f}, tx={tx:.2f}, ty={ty:.2f}, "
                        f"m01={m01:.4f}, m10={m10:.4f}"
                    )

        data.update({
            'T_f': T_f,
            'valid_T_f': valid_T_f,
            'num_inliers_f': num_inliers_f
        })

        return {}
