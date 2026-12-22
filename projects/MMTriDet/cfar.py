import math
from functools import partial
from typing import Callable, Any

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from einops.einops import rearrange
from timm.models.layers import DropPath

from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from mmrotate.registry import MODELS
from .position_encoding import PositionEncodingSine
from .transformer import CFARCoarseFeatureTransformer
from .coarse_matching import CoarseMatching
from .fine_process import FineProcess
from .fine_matching import FineSubMatching
from mmrotate.datasets.transforms.generate_coarseMatch_gt import spvs_coarse_affine



@MODELS.register_module()
class CFAR(BaseModule):
    def __init__(
            self,
            coarse: dict,
            match_coarse: dict,
            fine: dict,
            match_fine: dict,
            in_indices=(0, 1, 2),
            align_direction='ir_to_rgb',
            loss_align: dict | None = None,
            init_cfg=None
    ):
        super().__init__(init_cfg)
        assert len(in_indices) == 3, 'CFAR needs 3 scales (fine, medium, coarse)'
        assert align_direction in ['ir_to_rgb', 'rgb_to_ir'], \
            "align_direction must be 'ir_to_rgb' or 'rgb_to_ir'"
        self.in_indices = in_indices
        self.align_direction = align_direction
        self.with_loss_align = False
        if loss_align is not None:
            self.loss_align = MODELS.build(loss_align)
            self.with_loss_align = True

        self.pos_encoding = PositionEncodingSine(coarse['d_model'])
        self.coarse_FT = CFARCoarseFeatureTransformer(coarse)
        self.coarse_matching = CoarseMatching(match_coarse)

        self.fine_process = FineProcess(fine)

        self.fine_matching = FineSubMatching(match_fine)

    def _split_source_target_feats(self, x_rgb, x_ir):
        if self.align_direction == 'ir_to_rgb':
            # IR -> RGB
            feats_src = x_ir
            feats_tgt = x_rgb
            src_name = 'ir'
            tgt_name = 'rgb'

        elif self.align_direction == 'rgb_to_ir':
            # RGB -> IR
            feats_src = x_rgb
            feats_tgt = x_ir
            src_name = 'rgb'
            tgt_name = 'ir'

        else:
            raise ValueError(f'Unsupported align_direction: {self.align_direction}')

        return feats_src, feats_tgt, src_name, tgt_name

    def _restore_rgb_ir_order(self, outs_src_aligned, outs_tgt):
        if self.align_direction == 'ir_to_rgb':

            outs_rgb = outs_tgt
            outs_ir = outs_src_aligned

        elif self.align_direction == 'rgb_to_ir':

            outs_rgb = outs_src_aligned
            outs_ir = outs_tgt

        else:
            raise ValueError(f'Unsupported align_direction: {self.align_direction}')

        return outs_rgb, outs_ir

    def forward(self, x_rgb, x_ir, batch_data_samples=None, *, valid_shapes=None, canvas=None):
        mask = None
        if valid_shapes and any(tuple(s[:2]) != tuple(canvas) for s in valid_shapes):
            feature = x_rgb[self.in_indices[-1]]
            h, w = feature.shape[-2:]
            yy = (torch.arange(h, device=feature.device) + .5) * canvas[0] / h
            xx = (torch.arange(w, device=feature.device) + .5) * canvas[1] / w
            mask = torch.stack([(yy[:, None] < vh) & (xx[None, :] < vw)
                                for vh, vw in valid_shapes])
        return self._register_features(x_rgb, x_ir, batch_data_samples if self.training else None,
                                       mask_rgb=mask, mask_ir=mask)

    def _register_features(self, x_rgb, x_ir, batch_data_samples=None, mask_rgb=None, mask_ir=None):

        feats_src, feats_tgt, src_name, tgt_name = self._split_source_target_feats(
            x_rgb, x_ir
        )

        if self.align_direction == 'ir_to_rgb':
            mask_src = mask_ir
            mask_tgt = mask_rgb
        else:
            mask_src = mask_rgb
            mask_tgt = mask_ir

        feat_f_src, feat_m_src, feat_c_src = [
            feats_src[i] for i in self.in_indices
        ]
        feat_f_tgt, feat_m_tgt, feat_c_tgt = [
            feats_tgt[i] for i in self.in_indices
        ]

        bs = feat_c_src.size(0)

        if batch_data_samples is not None and hasattr(batch_data_samples[0], 'batch_input_shape'):
            img_shape = batch_data_samples[0].batch_input_shape
        else:
            img_shape = (feat_f_src.shape[2] * 4, feat_f_src.shape[3] * 4)

            if batch_data_samples is not None and mask_src is None and mask_tgt is None:
                mask_src_list = []
                mask_tgt_list = []

                stride_h_src = img_shape[0] / feat_c_src.shape[2]
                stride_w_src = img_shape[1] / feat_c_src.shape[3]

                stride_h_tgt = img_shape[0] / feat_c_tgt.shape[2]
                stride_w_tgt = img_shape[1] / feat_c_tgt.shape[3]

                for sample in batch_data_samples:
                    valid_h, valid_w = sample.img_shape

                    c_valid_h_src = int(valid_h / stride_h_src)
                    c_valid_w_src = int(valid_w / stride_w_src)

                    c_valid_h_tgt = int(valid_h / stride_h_tgt)
                    c_valid_w_tgt = int(valid_w / stride_w_tgt)

                    m_src = torch.zeros(
                        (feat_c_src.shape[2], feat_c_src.shape[3]),
                        dtype=torch.bool,
                        device=feat_c_src.device
                    )
                    m_src[:c_valid_h_src, :c_valid_w_src] = True

                    m_tgt = torch.zeros(
                        (feat_c_tgt.shape[2], feat_c_tgt.shape[3]),
                        dtype=torch.bool,
                        device=feat_c_tgt.device
                    )
                    m_tgt[:c_valid_h_tgt, :c_valid_w_tgt] = True

                    mask_src_list.append(m_src)
                    mask_tgt_list.append(m_tgt)

                mask_src = torch.stack(mask_src_list, dim=0)
                mask_tgt = torch.stack(mask_tgt_list, dim=0)

        trans_matrix_list = []

        if batch_data_samples is not None:
            for sample in batch_data_samples:
                T = sample.metainfo.get('trans_matrix', None)
                if T is None:
                    raise ValueError(
                        f"trans_matrix not found in metainfo. "
                        f"Current align_direction={self.align_direction}."
                    )

                if not torch.is_tensor(T):
                    T = torch.tensor(T, dtype=torch.float32)

                trans_matrix_list.append(T)

            trans_matrix = torch.stack(trans_matrix_list, dim=0)
        else:
            trans_matrix = None

        data = {
            'bs': bs,

            'hw0_i': img_shape,
            'hw1_i': img_shape,

            'hw0_f': feat_f_src.shape[2:],
            'hw1_f': feat_f_tgt.shape[2:],

            'hw0_m': feat_m_src.shape[2:],
            'hw1_m': feat_m_tgt.shape[2:],

            'hw0_c': feat_c_src.shape[2:],
            'hw1_c': feat_c_tgt.shape[2:],

            'align_direction': self.align_direction,
            'src_name': src_name,
            'tgt_name': tgt_name,
        }

        if trans_matrix is not None:
            data['trans_matrix'] = trans_matrix.to(feat_c_src.device)

        if mask_src is not None:
            data['mask0'] = mask_src
            data['mask1'] = mask_tgt

        feat_c_src_pre = feat_c_src.clone()
        feat_c_tgt_pre = feat_c_tgt.clone()

        feat_c_src = rearrange(
            self.pos_encoding(feat_c_src),
            'n c h w -> n (h w) c'
        )
        feat_c_tgt = rearrange(
            self.pos_encoding(feat_c_tgt),
            'n c h w -> n (h w) c'
        )

        mask_c_src = mask_c_tgt = None
        if 'mask0' in data:
            mask_c_src = data['mask0'].flatten(-2)
            mask_c_tgt = data['mask1'].flatten(-2)

        feat_c_src, feat_c_tgt = self.coarse_FT(
            feat_c_src,
            feat_c_tgt,
            mask_c_src,
            mask_c_tgt
        )

        if self.training and batch_data_samples is not None:
            spvs_coarse_affine(
                data,
                feat_size0=data['hw0_c'],
                feat_size1=data['hw1_c']
            )

        self.coarse_matching(
            feat_c_src,
            feat_c_tgt,
            data,
            mask_c0=mask_c_src,
            mask_c1=mask_c_tgt
        )

        feat_f_src_unfold, feat_f_tgt_unfold = self.fine_process(
            feat_f_src,
            feat_f_tgt,
            feat_m_src,
            feat_m_tgt,
            feat_c_src,
            feat_c_tgt,
            feat_c_src_pre,
            feat_c_tgt_pre,
            data
        )

        outs_src_aligned, outs_tgt = self.fine_matching(
            feat_f_src_unfold,
            feat_f_tgt_unfold,
            data,
            feats_src=feats_src,
            feats_tgt=feats_tgt
        )

        self._cached_pred_T = data.get('T_f', None)
        self._cached_valid_T_f = data.get('valid_T_f', None)
        self._cached_num_inliers_f = data.get('num_inliers_f', None)
        self._cached_loss_coarse = data.get('loss_coarse', None)

        outs_rgb, outs_ir = self._restore_rgb_ir_order(
            outs_src_aligned,
            outs_tgt
        )

        return outs_rgb, outs_ir

    def loss(self, batch_data_samples):
        pred_T = getattr(self, '_cached_pred_T', None)

        if pred_T is not None:
            device = pred_T.device
            dtype = pred_T.dtype
        else:
            try:
                param = next(self.parameters())
                device = param.device
                dtype = param.dtype
            except StopIteration:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                dtype = torch.float32

        loss_align = torch.zeros((), device=device, dtype=dtype)

        if not self.with_loss_align:
            losses = dict(loss_align_affine=loss_align)

            if getattr(self, '_cached_loss_coarse', None) is not None:
                losses['loss_coarse'] = self._cached_loss_coarse

            return losses
        if pred_T is None:
            losses = dict(loss_align_affine=loss_align)

            if getattr(self, '_cached_loss_coarse', None) is not None:
                losses['loss_coarse'] = self._cached_loss_coarse

            return losses

        pred_T = pred_T.to(device=device, dtype=dtype)

        if pred_T.ndim != 3:
            raise ValueError(f"pred_T should be [B, 2, 3] or [B, 3, 3], got {pred_T.shape}")

        if pred_T.shape[-2:] == (3, 3):
            pred_T_use = pred_T[:, :2, :]
        elif pred_T.shape[-2:] == (2, 3):
            pred_T_use = pred_T
        else:
            raise ValueError(f"Invalid pred_T shape: {pred_T.shape}")

        valid_T_f = getattr(self, '_cached_valid_T_f', None)

        if valid_T_f is not None:
            valid_T_f = valid_T_f.to(device=device).bool()
        else:
            valid_T_f = torch.ones(
                pred_T_use.shape[0],
                device=device,
                dtype=torch.bool
            )

        num_valid = 0

        for i, sample in enumerate(batch_data_samples):
            if i >= pred_T_use.shape[0]:
                break

            if not valid_T_f[i]:
                continue

            gt_T = sample.metainfo.get('trans_matrix', None)
            if gt_T is None:
                continue

            if not torch.is_tensor(gt_T):
                gt_T = torch.as_tensor(gt_T)

            gt_T = gt_T.to(device=device, dtype=dtype)

            if gt_T.shape == (3, 3):
                gt_T = gt_T[:2, :]
            elif gt_T.shape != (2, 3):
                raise ValueError(f"Invalid gt_T shape: {gt_T.shape}")
            H, W = 384.0, 480.0

            if hasattr(sample, 'batch_input_shape'):
                shape = sample.batch_input_shape
                H, W = float(shape[0]), float(shape[1])
            elif 'batch_input_shape' in sample.metainfo:
                shape = sample.metainfo['batch_input_shape']
                H, W = float(shape[0]), float(shape[1])
            elif 'img_shape' in sample.metainfo:
                shape = sample.metainfo['img_shape']
                H, W = float(shape[0]), float(shape[1])

            corners = torch.tensor(
                [
                    [0.0, W, W, 0.0],
                    [0.0, 0.0, H, H],
                    [1.0, 1.0, 1.0, 1.0],
                ],
                device=device,
                dtype=dtype
            )

            gt_corners = torch.matmul(gt_T, corners)
            pred_corners = torch.matmul(pred_T_use[i], corners)

            loss_align = loss_align + self.loss_align(
                pred_corners,
                gt_corners
            )

            num_valid += 1
        if num_valid > 0:
            loss_align = loss_align / num_valid
        else:
            loss_align = pred_T_use.sum() * 0.0

        losses = dict(loss_align_affine=loss_align)

        if getattr(self, '_cached_loss_coarse', None) is not None:
            losses['loss_coarse'] = self._cached_loss_coarse

        return losses
