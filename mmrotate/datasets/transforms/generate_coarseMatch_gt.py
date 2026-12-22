import torch


def create_meshgrid_torch(h, w, device, dtype=torch.float32):

    ys = torch.arange(h, device=device, dtype=dtype)
    xs = torch.arange(w, device=device, dtype=dtype)

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)

    return grid


def _parse_hw(hw):

    if isinstance(hw, torch.Size):
        hw = tuple(hw)

    if torch.is_tensor(hw):
        hw = hw.detach().cpu().tolist()

    assert len(hw) >= 2, f"Invalid hw: {hw}"

    H, W = hw[0], hw[1]
    return float(H), float(W)


@torch.no_grad()
def spvs_coarse_affine(
    data,
    feat_size0,
    feat_size1,
    mutual_check=False,
):

    assert 'trans_matrix' in data, "data must contain 'trans_matrix'"

    A = data['trans_matrix']
    if not torch.is_tensor(A):
        A = torch.as_tensor(A, dtype=torch.float32)

    assert A.ndim == 3 and A.shape[-2:] == (2, 3), \
        f"trans_matrix should be [B, 2, 3], got {A.shape}"

    device = A.device
    dtype = A.dtype

    N = int(data['bs'])

    H0, W0 = _parse_hw(data['hw0_i'])
    H1, W1 = _parse_hw(data['hw1_i'])

    h0, w0 = int(feat_size0[0]), int(feat_size0[1])
    h1, w1 = int(feat_size1[0]), int(feat_size1[1])

    assert A.shape[0] == N, \
        f"Batch size mismatch: data['bs']={N}, trans_matrix batch={A.shape[0]}"

    scale_x0 = W0 / float(w0)
    scale_y0 = H0 / float(h0)
    scale_x1 = W1 / float(w1)
    scale_y1 = H1 / float(h1)

    scale0 = torch.tensor([scale_x0, scale_y0], device=device, dtype=dtype)
    scale1 = torch.tensor([scale_x1, scale_y1], device=device, dtype=dtype)

    grid_pt0_c = create_meshgrid_torch(
        h0, w0, device=device, dtype=dtype
    ).reshape(1, h0 * w0, 2).repeat(N, 1, 1)

    grid_pt0_i = (grid_pt0_c + 0.5) * scale0 - 0.5
    ones = torch.ones_like(grid_pt0_i[..., :1])
    grid_pt0_h = torch.cat([grid_pt0_i, ones], dim=-1)  # [N, h0*w0, 3]

    w_pt0_i = torch.einsum('nij,nkj->nki', A, grid_pt0_h)

    w_pt0_c = (w_pt0_i + 0.5) / scale1 - 0.5
    w_pt0_c_round = w_pt0_c.round().long()

    valid = (
        (w_pt0_c_round[..., 0] >= 0) &
        (w_pt0_c_round[..., 0] < w1) &
        (w_pt0_c_round[..., 1] >= 0) &
        (w_pt0_c_round[..., 1] < h1)
    )

    if 'mask0' in data and 'mask1' in data:
        mask0 = data['mask0'].to(device=device)  # source mask, [N, h0, w0]
        mask1 = data['mask1'].to(device=device)  # target mask, [N, h1, w1]

        assert mask0.shape[-2:] == (h0, w0), \
            f"mask0 shape mismatch: expected {(h0, w0)}, got {mask0.shape[-2:]}"

        assert mask1.shape[-2:] == (h1, w1), \
            f"mask1 shape mismatch: expected {(h1, w1)}, got {mask1.shape[-2:]}"

        mask0_flat = mask0.reshape(N, -1).bool()
        valid = valid & mask0_flat

        b_ids_tmp, i_ids_tmp = torch.where(valid)

        if len(b_ids_tmp) > 0:
            x_tgt = w_pt0_c_round[b_ids_tmp, i_ids_tmp, 0]
            y_tgt = w_pt0_c_round[b_ids_tmp, i_ids_tmp, 1]

            target_valid = mask1[b_ids_tmp, y_tgt, x_tgt].bool()
            valid[b_ids_tmp[~target_valid], i_ids_tmp[~target_valid]] = False

    if mutual_check:
        A_h = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(N, 1, 1)
        A_h[:, :2, :] = A
        A_inv = torch.linalg.inv(A_h)[:, :2, :]  # [N, 2, 3]

        b_ids_tmp, i_ids_tmp = torch.where(valid)

        if len(b_ids_tmp) > 0:
            tgt_c = w_pt0_c_round[b_ids_tmp, i_ids_tmp].to(dtype=dtype)

            tgt_i = (tgt_c + 0.5) * scale1 - 0.5
            ones_tgt = torch.ones_like(tgt_i[..., :1])
            tgt_h = torch.cat([tgt_i, ones_tgt], dim=-1)

            src_back_i = torch.einsum(
                'bij,bj->bi',
                A_inv[b_ids_tmp],
                tgt_h
            )

            src_back_c = (src_back_i + 0.5) / scale0 - 0.5
            src_back_c_round = src_back_c.round().long()

            src_c_original = grid_pt0_c[b_ids_tmp, i_ids_tmp].long()

            mutual_valid = (
                (src_back_c_round[:, 0] == src_c_original[:, 0]) &
                (src_back_c_round[:, 1] == src_c_original[:, 1])
            )

            valid[b_ids_tmp[~mutual_valid], i_ids_tmp[~mutual_valid]] = False

    conf_matrix_gt = torch.zeros(
        N,
        h0 * w0,
        h1 * w1,
        device=device,
        dtype=dtype
    )

    b_ids, i_ids = torch.where(valid)

    if len(b_ids) > 0:
        j_ids = (
            w_pt0_c_round[b_ids, i_ids, 0] +
            w_pt0_c_round[b_ids, i_ids, 1] * w1
        )

        conf_matrix_gt[b_ids, i_ids, j_ids] = 1.0
        no_coarse_match = False

    else:
        print(
            "No GT coarse matches found. "
            f"align_direction={data.get('align_direction', 'unknown')}, "
            f"img_id={data.get('img_id', 'unknown')}"
        )

        b_ids = torch.zeros(1, device=device, dtype=torch.long)
        i_ids = torch.zeros(1, device=device, dtype=torch.long)
        j_ids = torch.zeros(1, device=device, dtype=torch.long)
        no_coarse_match = True

    data.update({
        'conf_matrix_gt': conf_matrix_gt,
        'spv_b_ids': b_ids,
        'spv_i_ids': i_ids,
        'spv_j_ids': j_ids,
        'no_coarse_match': no_coarse_match,
    })