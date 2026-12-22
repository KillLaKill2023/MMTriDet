import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange

INF = 1e9

def mask_border(m, b: int, v):

    if b <= 0:
        return

    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0:
        return

    m[:, :bd] = v
    m[:, :, :bd] = v
    m[:, :, :, :bd] = v
    m[:, :, :, :, :bd] = v

    h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
    h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v
        m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v
        m[b_idx, :, :, :, w1 - bd:] = v


def compute_max_candidates(p_m0, p_m1):

    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    max_cand = torch.sum(
        torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])
    return max_cand


class CoarseMatching(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        d_model = config['d_model']
        self.thr = config['thr']
        self.border_rm = config['border_rm']

        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']

        self.final_proj = nn.Linear(d_model, d_model, bias=True)
        self.temperature = config['dsmax_temperature']

        self.loss_config = config.get('loss_config', {
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'pos_w': 1.0,
            'weight': 1.0
        })
        self.pos_w = self.loss_config['pos_w']

    @staticmethod
    def _parse_hw(hw):

        if isinstance(hw, torch.Size):
            hw = tuple(hw)

        if torch.is_tensor(hw):
            hw = hw.detach().cpu().tolist()

        assert len(hw) >= 2, f"Invalid hw: {hw}"

        H, W = hw[0], hw[1]
        return float(H), float(W)

    @staticmethod
    def _coarse_ids_to_image_points(ids, data, side, b_ids=None, device=None):

        assert side in [0, 1]

        if device is None:
            device = ids.device

        H_i, W_i = CoarseMatching._parse_hw(data[f'hw{side}_i'])
        h_c, w_c = data[f'hw{side}_c']
        h_c, w_c = int(h_c), int(w_c)

        x = ids % w_c
        y = torch.div(ids, w_c, rounding_mode='trunc')

        pts_c = torch.stack([x, y], dim=1).to(device=device, dtype=torch.float32)

        scale_xy = torch.tensor(
            [W_i / float(w_c), H_i / float(h_c)],
            device=device,
            dtype=torch.float32
        )

        pts_i = (pts_c + 0.5) * scale_xy - 0.5

        scale_key = f'scale{side}'
        if scale_key in data and b_ids is not None:
            extra_scale = data[scale_key]

            if not torch.is_tensor(extra_scale):
                extra_scale = torch.tensor(extra_scale, device=device, dtype=pts_i.dtype)
            else:
                extra_scale = extra_scale.to(device=device, dtype=pts_i.dtype)

            if extra_scale.ndim == 0:
                pts_i = pts_i * extra_scale

            else:
                extra_scale = extra_scale[b_ids]

                if extra_scale.ndim == 1:
                    pts_i = pts_i * extra_scale[:, None]
                elif extra_scale.shape[-1] >= 2:
                    pts_i = pts_i * extra_scale[:, :2]

        return pts_i

    def _get_or_build_conf_gt(self, data, B, L, S, device):
        if 'conf_matrix_gt' in data:
            conf_gt = data['conf_matrix_gt'].to(device=device)

            if conf_gt.shape != (B, L, S):
                raise ValueError(
                    f"conf_matrix_gt shape mismatch: "
                    f"expected {(B, L, S)}, got {tuple(conf_gt.shape)}"
                )

            return conf_gt.bool()

        conf_gt = torch.zeros((B, L, S), dtype=torch.bool, device=device)

        if data.get('no_coarse_match', False):
            return conf_gt

        if all(k in data for k in ['spv_b_ids', 'spv_i_ids', 'spv_j_ids']):
            b_ids = data['spv_b_ids'].to(device=device)
            i_ids = data['spv_i_ids'].to(device=device)
            j_ids = data['spv_j_ids'].to(device=device)

            valid = (
                (b_ids >= 0) & (b_ids < B) &
                (i_ids >= 0) & (i_ids < L) &
                (j_ids >= 0) & (j_ids < S)
            )

            if valid.any():
                conf_gt[b_ids[valid], i_ids[valid], j_ids[valid]] = True

        return conf_gt

    def compute_coarse_loss(self, data, weight=None):
        conf_matrix_0_to_1 = data["conf_matrix_0_to_1"]
        conf_matrix_1_to_0 = data["conf_matrix_1_to_0"]
        conf_gt = data["conf_matrix_gt"].bool()

        pos_mask = conf_gt == 1

        if not pos_mask.any():
            zero_loss = (
                conf_matrix_0_to_1.sum() * 0.0 +
                conf_matrix_1_to_0.sum() * 0.0
            )
            return zero_loss

        conf_matrix_0_to_1 = torch.clamp(conf_matrix_0_to_1, 1e-6, 1.0 - 1e-6)
        conf_matrix_1_to_0 = torch.clamp(conf_matrix_1_to_0, 1e-6, 1.0 - 1e-6)

        alpha = self.loss_config['focal_alpha']
        gamma = self.loss_config['focal_gamma']

        loss_pos_0_to_1 = (
            -alpha *
            torch.pow(1.0 - conf_matrix_0_to_1[pos_mask], gamma) *
            conf_matrix_0_to_1[pos_mask].log()
        )

        loss_pos_1_to_0 = (
            -alpha *
            torch.pow(1.0 - conf_matrix_1_to_0[pos_mask], gamma) *
            conf_matrix_1_to_0[pos_mask].log()
        )

        loss_pos = loss_pos_0_to_1 + loss_pos_1_to_0

        if weight is not None:
            loss_pos = loss_pos * weight[pos_mask]

        loss_c = self.pos_w * loss_pos.mean()
        loss_c = loss_c * self.loss_config.get('weight', 1.0)

        return loss_c

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):


        feat_c0 = self.final_proj(feat_c0)
        feat_c1 = self.final_proj(feat_c1)

        feat_c0 = feat_c0 / feat_c0.shape[-1] ** 0.5
        feat_c1 = feat_c1 / feat_c1.shape[-1] ** 0.5

        sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1)
        sim_matrix = sim_matrix / self.temperature

        if mask_c0 is not None:
            assert mask_c1 is not None, "mask_c1 should not be None when mask_c0 is provided."

            valid_mask = (mask_c0[..., None] & mask_c1[:, None, :]).bool()
            sim_matrix = sim_matrix.masked_fill(~valid_mask, -INF)

        if self.training:
            conf_matrix_0_to_1 = F.softmax(sim_matrix, dim=2)
            conf_matrix_1_to_0 = F.softmax(sim_matrix, dim=1)

            data.update({
                'conf_matrix_0_to_1': conf_matrix_0_to_1,
                'conf_matrix_1_to_0': conf_matrix_1_to_0
            })

            B, L, S = conf_matrix_0_to_1.shape
            conf_gt = self._get_or_build_conf_gt(
                data=data,
                B=B,
                L=L,
                S=S,
                device=conf_matrix_0_to_1.device
            )

            data['conf_matrix_gt'] = conf_gt

            loss_coarse = self.compute_coarse_loss(data)
            data['loss_coarse'] = loss_coarse

            data.update(
                **self.get_coarse_match_training(
                    conf_matrix_0_to_1,
                    conf_matrix_1_to_0,
                    data
                )
            )

        else:
            data.update(
                **self.get_coarse_match_inference(sim_matrix, data)
            )

    @torch.no_grad()
    def get_coarse_match_training(self, conf_matrix_0_to_1, conf_matrix_1_to_0, data):

        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }

        device = conf_matrix_0_to_1.device

        mask_0_to_1 = (
            (conf_matrix_0_to_1 > self.thr) &
            (conf_matrix_0_to_1 == conf_matrix_0_to_1.max(dim=2, keepdim=True)[0])
        )

        mask_1_to_0 = (
            (conf_matrix_1_to_0 > self.thr) &
            (conf_matrix_1_to_0 == conf_matrix_1_to_0.max(dim=1, keepdim=True)[0])
        )

        mask = torch.logical_or(mask_0_to_1, mask_1_to_0)

        mask = rearrange(
            mask,
            'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
            **axes_lengths
        )

        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(
                mask,
                self.border_rm,
                False,
                data['mask0'],
                data['mask1']
            )

        mask = rearrange(
            mask,
            'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
            **axes_lengths
        )
        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)

        if len(b_ids) > 0:
            mconf = torch.maximum(
                conf_matrix_0_to_1[b_ids, i_ids, j_ids],
                conf_matrix_1_to_0[b_ids, i_ids, j_ids]
            )
        else:
            mconf = torch.empty(0, device=device, dtype=conf_matrix_0_to_1.dtype)

        if self.training:
            if 'mask0' not in data:
                num_candidates_max = mask.size(0) * max(mask.size(1), mask.size(2))
            else:
                num_candidates_max = compute_max_candidates(data['mask0'], data['mask1'])

            if torch.is_tensor(num_candidates_max):
                num_candidates_max = int(num_candidates_max.detach().cpu().item())
            else:
                num_candidates_max = int(num_candidates_max)

            num_matches_train = int(num_candidates_max * self.train_coarse_percent)

            num_matches_train = max(num_matches_train, self.train_pad_num_gt_min + 1)

            num_matches_pred = len(b_ids)

            has_gt = (
                all(k in data for k in ['spv_b_ids', 'spv_i_ids', 'spv_j_ids']) and
                (not data.get('no_coarse_match', False)) and
                len(data['spv_b_ids']) > 0
            )

            if has_gt:
                pred_capacity = max(num_matches_train - self.train_pad_num_gt_min, 0)

                if num_matches_pred <= pred_capacity:
                    pred_indices = torch.arange(num_matches_pred, device=device)
                else:
                    pred_indices = torch.randint(
                        num_matches_pred,
                        (pred_capacity,),
                        device=device
                    )

                num_gt = len(data['spv_b_ids'])

                num_gt_pad = max(
                    num_matches_train - len(pred_indices),
                    self.train_pad_num_gt_min
                )

                gt_pad_indices = torch.randint(
                    num_gt,
                    (num_gt_pad,),
                    device=device
                )

                mconf_gt = torch.zeros(
                    num_gt,
                    device=device,
                    dtype=conf_matrix_0_to_1.dtype
                )

                b_ids = torch.cat([
                    b_ids[pred_indices],
                    data['spv_b_ids'][gt_pad_indices].to(device)
                ], dim=0)

                i_ids = torch.cat([
                    i_ids[pred_indices],
                    data['spv_i_ids'][gt_pad_indices].to(device)
                ], dim=0)

                j_ids = torch.cat([
                    j_ids[pred_indices],
                    data['spv_j_ids'][gt_pad_indices].to(device)
                ], dim=0)

                mconf = torch.cat([
                    mconf[pred_indices],
                    mconf_gt[gt_pad_indices]
                ], dim=0)

            else:
                if num_matches_pred > num_matches_train:
                    pred_indices = torch.randint(
                        num_matches_pred,
                        (num_matches_train,),
                        device=device
                    )

                    b_ids = b_ids[pred_indices]
                    i_ids = i_ids[pred_indices]
                    j_ids = j_ids[pred_indices]
                    mconf = mconf[pred_indices]

                elif num_matches_pred == 0:
                    b_ids = torch.zeros(1, device=device, dtype=torch.long)
                    i_ids = torch.zeros(1, device=device, dtype=torch.long)
                    j_ids = torch.zeros(1, device=device, dtype=torch.long)
                    mconf = torch.zeros(1, device=device, dtype=conf_matrix_0_to_1.dtype)

        coarse_matches = {
            'b_ids': b_ids,
            'i_ids': i_ids,
            'j_ids': j_ids
        }

        mkpts0_c = self._coarse_ids_to_image_points(
            ids=i_ids,
            data=data,
            side=0,
            b_ids=b_ids,
            device=device
        )

        mkpts1_c = self._coarse_ids_to_image_points(
            ids=j_ids,
            data=data,
            side=1,
            b_ids=b_ids,
            device=device
        )

        pred_mask = mconf != 0

        coarse_matches.update({
            'gt_mask': mconf == 0,

            'm_bids': b_ids[pred_mask],
            'mkpts0_c': mkpts0_c[pred_mask],
            'mkpts1_c': mkpts1_c[pred_mask],
            'mconf': mconf[pred_mask]
        })

        return coarse_matches

    @torch.no_grad()
    def get_coarse_match_inference(self, sim_matrix, data):
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }

        device = sim_matrix.device

        conf_matrix_0_to_1 = F.softmax(sim_matrix, dim=2)

        mask_0_to_1 = (
            (conf_matrix_0_to_1 > self.thr) &
            (conf_matrix_0_to_1 == conf_matrix_0_to_1.max(dim=2, keepdim=True)[0])
        )

        conf_matrix_1_to_0 = F.softmax(sim_matrix, dim=1)

        mask_1_to_0 = (
            (conf_matrix_1_to_0 > self.thr) &
            (conf_matrix_1_to_0 == conf_matrix_1_to_0.max(dim=1, keepdim=True)[0])
        )

        mask = torch.logical_or(mask_0_to_1, mask_1_to_0)

        mask = rearrange(
            mask,
            'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
            **axes_lengths
        )

        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(
                mask,
                self.border_rm,
                False,
                data['mask0'],
                data['mask1']
            )

        mask = rearrange(
            mask,
            'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
            **axes_lengths
        )

        b_ids, i_ids, j_ids = mask.nonzero(as_tuple=True)

        if len(b_ids) > 0:
            mconf = torch.maximum(
                conf_matrix_0_to_1[b_ids, i_ids, j_ids],
                conf_matrix_1_to_0[b_ids, i_ids, j_ids]
            )
        else:
            mconf = torch.empty(0, device=device, dtype=sim_matrix.dtype)

        coarse_matches = {
            'b_ids': b_ids,
            'i_ids': i_ids,
            'j_ids': j_ids
        }

        mkpts0_c = self._coarse_ids_to_image_points(
            ids=i_ids,
            data=data,
            side=0,
            b_ids=b_ids,
            device=device
        )

        mkpts1_c = self._coarse_ids_to_image_points(
            ids=j_ids,
            data=data,
            side=1,
            b_ids=b_ids,
            device=device
        )

        coarse_matches.update({
            'm_bids': b_ids,
            'mkpts0_c': mkpts0_c,
            'mkpts1_c': mkpts1_c,
            'mconf': mconf
        })

        return coarse_matches
