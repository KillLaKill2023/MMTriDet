import os
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from mmengine.dist import get_rank
from mmengine.model import BaseModule

from mmrotate.registry import MODELS
from mmrotate.structures.bbox import rbox2qbox
from projects.dvtrans.paired_geometry import modalities


def _weighted_mean(loss_map: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    weight = weight.to(dtype=loss_map.dtype)
    return (loss_map * weight).sum() / weight.sum().clamp_min(eps)


class _ResidualDenseBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        growth_channels: int = 32,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for layer_idx in range(num_layers):
            in_channels = channels + layer_idx * growth_channels
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, growth_channels, 3, padding=1),
                    nn.ReLU(inplace=True),
                )
            )
        self.fuse = nn.Conv2d(channels + num_layers * growth_channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        features = [x]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return x + self.fuse(torch.cat(features, dim=1))


class _SelectiveKernelBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilations: Sequence[int] = (1, 2),
        reduction: int = 16,
    ) -> None:
        super().__init__()
        if not dilations:
            raise ValueError("dilations must not be empty")
        self.num_branches = len(dilations)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
                    nn.ReLU(inplace=True),
                )
                for dilation in dilations
            ]
        )
        squeeze_channels = max(channels // reduction, 8)
        self.attention = nn.Sequential(
            nn.Linear(channels, squeeze_channels),
            nn.ReLU(inplace=True),
            nn.Linear(squeeze_channels, channels * self.num_branches),
        )

    def forward(self, x: Tensor) -> Tensor:
        branch_feats = torch.stack([branch(x) for branch in self.branches], dim=1)
        pooled = branch_feats.sum(dim=1).mean(dim=(-2, -1))
        attn = self.attention(pooled).view(
            x.size(0), self.num_branches, x.size(1), 1, 1
        )
        attn = torch.softmax(attn, dim=1)
        return (branch_feats * attn).sum(dim=1)


class _LayerFusionBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 96,
        growth_channels: int = 32,
        num_dense_layers: int = 3,
        use_selective_kernel: bool = True,
        sk_dilations: Sequence[int] = (1, 2),
        weight_activation: str = "softmax",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if weight_activation not in ("softmax", "sigmoid"):
            raise ValueError(
                f"Unsupported weight_activation: {weight_activation}. "
                "Expected 'softmax' or 'sigmoid'."
            )
        self.weight_activation = weight_activation
        self.eps = eps
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels * 4, hidden_channels, 1),
            nn.ReLU(inplace=True),
        )
        self.rdb = _ResidualDenseBlock(
            channels=hidden_channels,
            growth_channels=growth_channels,
            num_layers=num_dense_layers,
        )
        self.context = (
            _SelectiveKernelBlock(hidden_channels, dilations=sk_dilations)
            if use_selective_kernel
            else nn.Identity()
        )
        self.weight_head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, 1),
        )

    def _apply_weight_activation(self, logits: Tensor) -> Tensor:
        if self.weight_activation == "softmax":
            return torch.softmax(logits, dim=1)
        weights = torch.sigmoid(logits)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(self.eps)

    def forward(self, feat_vis: Tensor, feat_ir: Tensor) -> Tuple[Tensor, Tensor]:
        pair = torch.cat(
            [feat_vis, feat_ir, (feat_vis - feat_ir).abs(), feat_vis * feat_ir],
            dim=1,
        )
        hidden = self.context(self.rdb(self.input_proj(pair)))
        weight_map = self._apply_weight_activation(self.weight_head(hidden))
        fused_feat = weight_map[:, 0:1] * feat_vis + weight_map[:, 1:2] * feat_ir
        return fused_feat, weight_map


class _FeatureLossDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        pixel_channels: int = 64,
        growth_channels: int = 32,
    ) -> None:
        super().__init__()
        mid_channels = max(pixel_channels // 2, 16)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, pixel_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            _ResidualDenseBlock(
                channels=pixel_channels,
                growth_channels=max(growth_channels // 2, 16),
                num_layers=2,
            ),
            nn.Conv2d(pixel_channels, mid_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


@MODELS.register_module()
class FusionLoss(nn.Module):
    def __init__(
        self,
        loss_grad_weight: float = 1.0,
        loss_ssim_weight: float = 1.0,
        loss_target_weight: float = 1.0,
        grad_type: str = "sobel",
        ssim_window: int = 7,
        bg_weight: float = 1.0,
        fg_weight: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if grad_type not in ("sobel", "finite"):
            raise ValueError(f"Unsupported grad_type: {grad_type}")
        if ssim_window % 2 != 1:
            raise ValueError("ssim_window must be odd")

        self.loss_grad_weight = loss_grad_weight
        self.loss_ssim_weight = loss_ssim_weight
        self.loss_target_weight = loss_target_weight
        self.grad_type = grad_type
        self.ssim_window = ssim_window
        self.bg_weight = bg_weight
        self.fg_weight = fg_weight
        self.eps = eps

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def _gradient(self, img: Tensor) -> Tensor:
        if self.grad_type == "finite":
            grad_x = img[..., :, 1:] - img[..., :, :-1]
            grad_y = img[..., 1:, :] - img[..., :-1, :]
            grad_x = F.pad(grad_x, (0, 1, 0, 0))
            grad_y = F.pad(grad_y, (0, 0, 0, 1))
            return grad_x.abs() + grad_y.abs()

        channels = img.size(1)
        sobel_x = self.sobel_x.to(dtype=img.dtype, device=img.device).repeat(
            channels, 1, 1, 1
        )
        sobel_y = self.sobel_y.to(dtype=img.dtype, device=img.device).repeat(
            channels, 1, 1, 1
        )
        grad_x = F.conv2d(img, sobel_x, padding=1, groups=channels)
        grad_y = F.conv2d(img, sobel_y, padding=1, groups=channels)
        return grad_x.abs() + grad_y.abs()

    def _ssim_map(self, img1: Tensor, img2: Tensor) -> Tensor:
        pad = self.ssim_window // 2
        mu1 = F.avg_pool2d(img1, self.ssim_window, stride=1, padding=pad)
        mu2 = F.avg_pool2d(img2, self.ssim_window, stride=1, padding=pad)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu12 = mu1 * mu2

        sigma1_sq = (
            F.avg_pool2d(img1 * img1, self.ssim_window, stride=1, padding=pad)
            - mu1_sq
        )
        sigma2_sq = (
            F.avg_pool2d(img2 * img2, self.ssim_window, stride=1, padding=pad)
            - mu2_sq
        )
        sigma12 = (
            F.avg_pool2d(img1 * img2, self.ssim_window, stride=1, padding=pad)
            - mu12
        )

        c1 = 0.01**2
        c2 = 0.03**2
        numerator = (2 * mu12 + c1) * (2 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return (numerator / denominator.clamp_min(self.eps)).clamp(0.0, 1.0)

    def build_target_mask(
        self,
        batch_data_samples,
        img_shape: Tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        height, width = img_shape
        mask = torch.zeros(
            (len(batch_data_samples), 1, height, width),
            device=device,
            dtype=dtype,
        )

        for batch_idx, data_sample in enumerate(batch_data_samples):
            if not hasattr(data_sample, "gt_instances"):
                continue
            bboxes = data_sample.gt_instances.get("bboxes", None)
            if bboxes is None:
                continue
            if hasattr(bboxes, "tensor"):
                bboxes = bboxes.tensor
            bboxes = bboxes.to(device=device, dtype=dtype)
            if bboxes.numel() == 0:
                continue

            if bboxes.size(-1) == 5:
                polygons = rbox2qbox(bboxes).view(-1, 4, 2)
            elif bboxes.size(-1) == 8:
                polygons = bboxes.view(-1, 4, 2)
            else:
                continue

            for polygon in polygons:
                x_min = max(int(torch.floor(polygon[:, 0].min()).item()), 0)
                y_min = max(int(torch.floor(polygon[:, 1].min()).item()), 0)
                x_max = min(int(torch.ceil(polygon[:, 0].max()).item()), width - 1)
                y_max = min(int(torch.ceil(polygon[:, 1].max()).item()), height - 1)
                if x_max < x_min or y_max < y_min:
                    continue

                ys = torch.arange(y_min, y_max + 1, device=device, dtype=dtype)
                xs = torch.arange(x_min, x_max + 1, device=device, dtype=dtype)
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                points = torch.stack([grid_x + 0.5, grid_y + 0.5], dim=-1)

                next_polygon = torch.roll(polygon, shifts=-1, dims=0)
                edges = next_polygon - polygon
                rel = points.unsqueeze(0) - polygon.view(4, 1, 1, 2)
                cross = (
                    edges[:, 0].view(4, 1, 1) * rel[..., 1]
                    - edges[:, 1].view(4, 1, 1) * rel[..., 0]
                )
                inside = (cross >= -self.eps).all(dim=0) | (
                    cross <= self.eps
                ).all(dim=0)
                mask[
                    batch_idx,
                    0,
                    y_min : y_max + 1,
                    x_min : x_max + 1,
                ] = torch.maximum(
                    mask[
                        batch_idx,
                        0,
                        y_min : y_max + 1,
                        x_min : x_max + 1,
                    ],
                    inside.to(dtype=dtype),
                )

        return mask

    def forward(
        self,
        fused_img: Tensor,
        vis_img: Tensor,
        ir_warp: Tensor,
        valid_mask: Tensor,
        batch_data_samples,
    ) -> Dict[str, Tensor]:
        target_shape = fused_img.shape[-2:]
        if vis_img.shape[-2:] != target_shape:
            vis_img = F.interpolate(vis_img, size=target_shape, mode="bilinear", align_corners=False)
        if ir_warp.shape[-2:] != target_shape:
            ir_warp = F.interpolate(ir_warp, size=target_shape, mode="bilinear", align_corners=False)
        if valid_mask.shape[-2:] != target_shape:
            valid_mask = F.interpolate(valid_mask, size=target_shape, mode="nearest")

        valid_mask = valid_mask.to(dtype=fused_img.dtype).clamp(0.0, 1.0)
        target_mask = self.build_target_mask(
            batch_data_samples=batch_data_samples,
            img_shape=target_shape,
            device=fused_img.device,
            dtype=fused_img.dtype,
        )

        grad_fused = self._gradient(fused_img)
        grad_vis = self._gradient(vis_img)
        grad_ir = self._gradient(ir_warp)
        target_grad = torch.maximum(grad_vis, grad_ir)
        loss_grad = _weighted_mean((grad_fused - target_grad).abs(), valid_mask, self.eps)

        ssim_loss_map = (1.0 - self._ssim_map(fused_img, vis_img)) + (
            1.0 - self._ssim_map(fused_img, ir_warp)
        )
        loss_ssim = _weighted_mean(ssim_loss_map, valid_mask, self.eps)

        fg_target = 0.7 * ir_warp + 0.3 * vis_img
        bg_target = 0.7 * vis_img + 0.3 * ir_warp
        pixel_target = target_mask * fg_target.detach() + (
            1.0 - target_mask
        ) * bg_target.detach()
        target_weight = valid_mask * (
            self.bg_weight + target_mask * (self.fg_weight - self.bg_weight)
        )
        loss_target = _weighted_mean(
            (fused_img - pixel_target).abs(),
            target_weight,
            self.eps,
        )

        return dict(
            loss_fusion_grad=loss_grad * self.loss_grad_weight,
            loss_fusion_ssim=loss_ssim * self.loss_ssim_weight,
            loss_fusion_target=loss_target * self.loss_target_weight,
            log_fusion_valid_ratio=valid_mask.detach().mean(),
            log_fusion_target_ratio=target_mask.detach().mean(),
        )


@MODELS.register_module()
class PSHF(BaseModule):
    def __init__(
        self,
        align_direction,
        in_channels_list: Sequence[int],
        mode: str = "replace_add",
        supervise_indices: Sequence[int] = (0, 1),
        pixel_base_level: int = 0,
        hidden_channels: int = 96,
        pixel_channels: int = 64,
        growth_channels: int = 32,
        num_dense_layers: int = 3,
        use_selective_kernel: bool = True,
        sk_dilations: Sequence[int] = (1, 2),
        weight_activation: str = "softmax",
        loss_fusion: Optional[dict] = None,
        test_vis_cfg: Optional[dict] = None,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if mode not in ("replace_add", "aux_only", "concat_project"):
            raise ValueError(
                f"Unsupported fusion supervisor mode: {mode}. "
                "Expected replace_add, aux_only, or concat_project."
            )
        if weight_activation not in ("softmax", "sigmoid"):
            raise ValueError(
                f"Unsupported weight_activation: {weight_activation}. "
                "Expected 'softmax' or 'sigmoid'."
            )

        if isinstance(supervise_indices, int):
            supervise_indices = (supervise_indices,)
        if isinstance(sk_dilations, int):
            sk_dilations = (sk_dilations,)

        self.in_channels_list = list(in_channels_list)
        self.mode = mode
        self.supervise_indices = tuple(int(idx) for idx in supervise_indices)
        self.pixel_base_level = int(pixel_base_level)
        self.pixel_channels = int(pixel_channels)
        self.weight_activation = weight_activation
        self.eps = 1e-6
        self.test_vis_cfg = dict(
            enable=False,
            save_dir="output/mmtridet_fusion_vis",
            max_samples=100,
            weight_indices=(0, 1),
            save_input=True,
            save_weights=True,
        )
        if test_vis_cfg is not None:
            self.test_vis_cfg.update(test_vis_cfg)
        if isinstance(self.test_vis_cfg["weight_indices"], int):
            self.test_vis_cfg["weight_indices"] = (
                self.test_vis_cfg["weight_indices"],
            )
        else:
            self.test_vis_cfg["weight_indices"] = tuple(
                int(idx) for idx in self.test_vis_cfg["weight_indices"]
            )
        self._test_vis_saved = 0

        if not self.in_channels_list:
            raise ValueError("in_channels_list must not be empty")
        if not self.supervise_indices:
            raise ValueError("supervise_indices must not be empty")
        if not 0 <= self.pixel_base_level < len(self.in_channels_list):
            raise ValueError("pixel_base_level is out of range")
        for idx in self.supervise_indices:
            if not 0 <= idx < len(self.in_channels_list):
                raise ValueError(f"supervise index {idx} is out of range")

        self.fusion_blocks = nn.ModuleList(
            [
                _LayerFusionBlock(
                    in_channels=channels,
                    hidden_channels=hidden_channels,
                    growth_channels=growth_channels,
                    num_dense_layers=num_dense_layers,
                    use_selective_kernel=use_selective_kernel,
                    sk_dilations=sk_dilations,
                    weight_activation=weight_activation,
                    eps=self.eps,
                )
                for channels in self.in_channels_list
            ]
        )
        self.concat_projectors = (
            nn.ModuleList(
                [
                    nn.Conv2d(channels * 3, channels, 1)
                    for channels in self.in_channels_list
                ]
            )
            if self.mode == "concat_project"
            else None
        )
        self.supervise_projectors = nn.ModuleDict(
            {
                str(idx): nn.Conv2d(self.in_channels_list[idx], self.pixel_channels, 1)
                for idx in self.supervise_indices
            }
        )
        self.loss_decoder = _FeatureLossDecoder(
            in_channels=self.pixel_channels * len(self.supervise_indices),
            pixel_channels=self.pixel_channels,
            growth_channels=growth_channels,
        )
        self.loss_fusion = MODELS.build(loss_fusion) if loss_fusion is not None else None
        self.source, self.reference = modalities(align_direction)

    @staticmethod
    def _gray_from_unit_img(img: Tensor, use_luminance: bool) -> Tensor:
        if img.size(1) == 1:
            return img
        if use_luminance and img.size(1) >= 3:
            coeff = img.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            return (img[:, :3] * coeff).sum(dim=1, keepdim=True)
        return img[:, :1]

    @staticmethod
    def _denormalize(
        img: Tensor,
        data_preprocessor,
        mean_name: str,
        std_name: str,
    ) -> Tensor:
        if data_preprocessor is None:
            return img.clamp(0.0, 1.0)

        mean = getattr(data_preprocessor, mean_name, None)
        std = getattr(data_preprocessor, std_name, None)
        if (mean is None or std is None) and mean_name == "mean2":
            mean = getattr(data_preprocessor, "mean", None)
            std = getattr(data_preprocessor, "std", None)
        if mean is None or std is None:
            return img.clamp(0.0, 1.0)

        mean = mean.to(device=img.device, dtype=img.dtype).view(1, -1, 1, 1)
        std = std.to(device=img.device, dtype=img.dtype).view(1, -1, 1, 1)
        if mean.size(1) != img.size(1):
            mean = mean[:, :1]
            std = std[:, :1]
        return (img * std + mean).div(255.0).clamp(0.0, 1.0)

    @staticmethod
    def _make_valid_mask(
        batch_data_samples,
        shape: Tuple[int, int],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        height, width = shape
        if batch_data_samples is None:
            return torch.ones(
                (batch_size, 1, height, width),
                device=device,
                dtype=dtype,
            )

        mask = torch.zeros(
            (batch_size, 1, height, width),
            device=device,
            dtype=dtype,
        )
        for idx, data_sample in enumerate(batch_data_samples):
            valid_shape = data_sample.metainfo.get(
                "img_shape",
                data_sample.metainfo.get("batch_input_shape", shape),
            )
            valid_h = min(int(valid_shape[0]), height)
            valid_w = min(int(valid_shape[1]), width)
            mask[idx, :, :valid_h, :valid_w] = 1.0
        return mask

    @staticmethod
    def _normalize_matrix(
        matrix: Optional[Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[Tensor]:
        if matrix is None:
            return None
        matrix = matrix.to(device=device, dtype=dtype)
        if matrix.dim() == 2:
            matrix = matrix.unsqueeze(0).expand(batch_size, -1, -1)
        elif matrix.dim() == 3 and matrix.size(0) == 1 and batch_size > 1:
            matrix = matrix.expand(batch_size, -1, -1)
        if matrix.dim() != 3 or matrix.size(0) != batch_size:
            raise ValueError(f"Invalid transform matrix shape: {matrix.shape}")
        return matrix

    @staticmethod
    def _warp_source_to_target(
        src: Tensor,
        matrix: Tensor,
        out_shape: Tuple[int, int],
    ) -> Tensor:
        if matrix.shape[-2:] == (2, 3):
            row = matrix.new_zeros((matrix.size(0), 1, 3))
            row[:, 0, 2] = 1.0
            matrix = torch.cat([matrix, row], dim=1)
        elif matrix.shape[-2:] != (3, 3):
            raise ValueError(f"Invalid transform matrix shape: {matrix.shape}")

        batch_size, _, src_h, src_w = src.shape
        out_h, out_w = out_shape
        try:
            matrix_inv = torch.linalg.inv(matrix)
        except RuntimeError:
            matrix_inv = torch.linalg.pinv(matrix)

        ys = torch.arange(out_h, device=src.device, dtype=src.dtype)
        xs = torch.arange(out_w, device=src.device, dtype=src.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ones = torch.ones_like(grid_x)
        target_grid = torch.stack([grid_x, grid_y, ones], dim=-1)
        target_grid = target_grid.view(1, out_h * out_w, 3).repeat(
            batch_size, 1, 1
        )

        src_grid = torch.einsum("bij,bnj->bni", matrix_inv, target_grid)
        z_src = src_grid[..., 2]
        z_src = torch.where(
            z_src.abs() < 1e-6,
            z_src.new_full(z_src.shape, 1e-6),
            z_src,
        )
        x_src = src_grid[..., 0] / z_src
        y_src = src_grid[..., 1] / z_src

        x_norm = 2.0 * (x_src + 0.5) / float(src_w) - 1.0
        y_norm = 2.0 * (y_src + 0.5) / float(src_h) - 1.0
        grid = torch.stack([x_norm, y_norm], dim=-1).view(
            batch_size, out_h, out_w, 2
        )

        return F.grid_sample(
            src,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )

    def _prepare_image_tensors(self, imgs_vis, imgs_ir, batch_data_samples,
                               data_preprocessor=None, align_matrix=None, align_matrix_valid=None):
        if self.reference == 'rgb':
            return self._prepare_rgb_reference_tensors(
                imgs_vis, imgs_ir, batch_data_samples, data_preprocessor,
                align_matrix, align_matrix_valid)
        if imgs_ir.shape[-2:] != imgs_vis.shape[-2:]:
            raise ValueError('DVTrans requires a shared image canvas')
        out = self._prepare_rgb_reference_tensors(
            imgs_vis, imgs_ir, batch_data_samples, data_preprocessor,
            None, align_matrix_valid)
        if align_matrix is not None:
            vis = out['vis_rgb']
            hw = imgs_ir.shape[-2:]
            matrix = self._normalize_matrix(align_matrix, vis.size(0), vis.device, vis.dtype)
            out['vis_rgb'] = self._warp_source_to_target(vis, matrix, hw)
            out['vis_gray'] = self._gray_from_unit_img(out['vis_rgb'], use_luminance=True)
            valid = out['valid_mask']
            out['valid_mask'] = valid * self._warp_source_to_target(valid, matrix, hw).clamp(0., 1.)
            out['has_pred_matrix'] = vis.new_tensor(1.)
            if align_matrix_valid is None:
                out['cfar_valid_ratio'] = vis.new_tensor(1.)
        return out

    def _prepare_rgb_reference_tensors(
        self,
        imgs_vis: Tensor,
        imgs_ir: Tensor,
        batch_data_samples,
        data_preprocessor=None,
        align_matrix: Optional[Tensor] = None,
        align_matrix_valid: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        vis_unit = self._denormalize(
            imgs_vis,
            data_preprocessor=data_preprocessor,
            mean_name="mean",
            std_name="std",
        )
        ir_unit = self._denormalize(
            imgs_ir,
            data_preprocessor=data_preprocessor,
            mean_name="mean2",
            std_name="std2",
        )
        vis_gray = self._gray_from_unit_img(vis_unit, use_luminance=True)
        ir_gray = self._gray_from_unit_img(ir_unit, use_luminance=False)
        batch_size = vis_gray.size(0)
        target_shape = vis_gray.shape[-2:]

        ir_valid = self._make_valid_mask(
            batch_data_samples=batch_data_samples,
            shape=ir_gray.shape[-2:],
            batch_size=batch_size,
            device=ir_gray.device,
            dtype=ir_gray.dtype,
        )
        vis_valid = self._make_valid_mask(
            batch_data_samples=batch_data_samples,
            shape=target_shape,
            batch_size=batch_size,
            device=vis_gray.device,
            dtype=vis_gray.dtype,
        )

        pred_matrix = self._normalize_matrix(
            align_matrix,
            batch_size=batch_size,
            device=ir_gray.device,
            dtype=ir_gray.dtype,
        )
        has_pred_matrix = pred_matrix is not None

        if align_matrix_valid is None:
            default_valid = 1.0 if has_pred_matrix else 0.0
            cfar_valid = ir_gray.new_full((batch_size,), default_valid)
        else:
            cfar_valid = align_matrix_valid.to(
                device=ir_gray.device,
                dtype=ir_gray.dtype,
            ).reshape(-1)
            if cfar_valid.numel() == 1 and batch_size > 1:
                cfar_valid = cfar_valid.expand(batch_size)
            elif cfar_valid.numel() != batch_size:
                cfar_valid = cfar_valid.new_full((batch_size,), float(has_pred_matrix))

        if has_pred_matrix:
            ir_warp = self._warp_source_to_target(ir_gray, pred_matrix, target_shape)
            valid_mask = self._warp_source_to_target(ir_valid, pred_matrix, target_shape)
            valid_mask = valid_mask.clamp(0.0, 1.0) * vis_valid
        else:
            ir_warp = F.interpolate(
                ir_gray,
                size=target_shape,
                mode="bilinear",
                align_corners=False,
            )
            valid_mask = vis_valid

        return dict(
            vis_rgb=vis_unit[:, :3],
            vis_gray=vis_gray,
            ir_warp=ir_warp,
            valid_mask=valid_mask,
            has_pred_matrix=vis_gray.new_tensor(float(has_pred_matrix)),
            cfar_valid_ratio=cfar_valid.detach().mean(),
        )

    def _build_loss_proxy(
        self,
        weighted_fused_feats: Sequence[Tensor],
        image_shape: Tuple[int, int],
    ) -> Tensor:
        pixel_shape = weighted_fused_feats[self.pixel_base_level].shape[-2:]
        projected_feats = []
        for idx in self.supervise_indices:
            projected = self.supervise_projectors[str(idx)](weighted_fused_feats[idx])
            if projected.shape[-2:] != pixel_shape:
                projected = F.interpolate(
                    projected,
                    size=pixel_shape,
                    mode="bilinear",
                    align_corners=False,
                )
            projected_feats.append(projected)

        proxy_low = self.loss_decoder(torch.cat(projected_feats, dim=1))
        if proxy_low.shape[-2:] != image_shape:
            proxy = F.interpolate(
                proxy_low,
                size=image_shape,
                mode="bilinear",
                align_corners=False,
            )
        else:
            proxy = proxy_low
        return proxy.clamp(0.0, 1.0)

    @staticmethod
    def _tensor_to_uint8_gray(img: Tensor) -> Tensor:
        if img.dim() == 3:
            img = img[0]
        img = img.detach().float().cpu().clamp(0.0, 1.0)
        img = (img * 255.0).round().to(torch.uint8)
        return img.unsqueeze(-1).repeat(1, 1, 3)

    @staticmethod
    def _fused_luminance_to_rgb(vis_rgb: Tensor, fused_img: Tensor) -> Tensor:
        """Restore visible-image chroma around the predicted fused luminance."""
        vis_rgb = vis_rgb[:3].detach().float().clamp(0.0, 1.0)
        fused_y = fused_img[:1].detach().float().clamp(0.0, 1.0)
        red, green, blue = vis_rgb.unbind(dim=0)
        cb = -0.168736 * red - 0.331264 * green + 0.5 * blue + 0.5
        cr = 0.5 * red - 0.418688 * green - 0.081312 * blue + 0.5
        fused_y = fused_y[0]
        fused_rgb = torch.stack(
            [
                fused_y + 1.402 * (cr - 0.5),
                fused_y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5),
                fused_y + 1.772 * (cb - 0.5),
            ],
            dim=0,
        )
        return fused_rgb.clamp(0.0, 1.0)

    @staticmethod
    def _tensor_rgb_to_uint8_bgr(img: Tensor) -> Tensor:
        img = img.detach().float().cpu().clamp(0.0, 1.0)
        img = (img * 255.0).round().to(torch.uint8)
        return img[[2, 1, 0]].permute(1, 2, 0).contiguous()

    @staticmethod
    def _sample_name(data_sample, fallback: str) -> str:
        if data_sample is None:
            return fallback
        img_path = data_sample.metainfo.get("img_path", None)
        if img_path:
            name = os.path.splitext(os.path.basename(img_path))[0]
            return name or fallback
        return fallback

    def _maybe_save_test_visualization(
        self,
        fusion_info: Dict[str, Tensor],
        batch_data_samples=None,
    ) -> None:
        if self.training or not self.test_vis_cfg["enable"]:
            return
        if get_rank() != 0:
            return

        max_samples = int(self.test_vis_cfg["max_samples"])
        if max_samples <= 0 or self._test_vis_saved >= max_samples:
            return
        if fusion_info.get("fused_img", None) is None:
            return

        import cv2

        save_dir = self.test_vis_cfg["save_dir"]
        os.makedirs(save_dir, exist_ok=True)

        fused_img = fusion_info["fused_img"]
        vis_rgb = fusion_info.get("vis_rgb", None)
        vis_gray = fusion_info.get("vis_gray", None)
        ir_warp = fusion_info.get("ir_warp", None)
        valid_mask = fusion_info.get("valid_mask", None)
        weight_maps = fusion_info.get("weight_maps", ())
        batch_size = fused_img.size(0)
        image_shape = fused_img.shape[-2:]

        for sample_idx in range(batch_size):
            if self._test_vis_saved >= max_samples:
                break

            panels = []
            if self.test_vis_cfg["save_input"]:
                if vis_rgb is not None and vis_rgb.size(1) >= 3:
                    panels.append(
                        self._tensor_rgb_to_uint8_bgr(vis_rgb[sample_idx])
                    )
                elif vis_gray is not None:
                    panels.append(self._tensor_to_uint8_gray(vis_gray[sample_idx]))
                if ir_warp is not None:
                    panels.append(self._tensor_to_uint8_gray(ir_warp[sample_idx]))
            if vis_rgb is not None and vis_rgb.size(1) >= 3:
                fused_rgb = self._fused_luminance_to_rgb(
                    vis_rgb[sample_idx],
                    fused_img[sample_idx],
                )
                panels.append(self._tensor_rgb_to_uint8_bgr(fused_rgb))
            else:
                panels.append(self._tensor_to_uint8_gray(fused_img[sample_idx]))
            if valid_mask is not None:
                panels.append(self._tensor_to_uint8_gray(valid_mask[sample_idx]))

            if self.test_vis_cfg["save_weights"]:
                for level_idx in self.test_vis_cfg["weight_indices"]:
                    if not 0 <= level_idx < len(weight_maps):
                        continue
                    weight_map = weight_maps[level_idx][sample_idx : sample_idx + 1, 1:2]
                    weight_map = F.interpolate(
                        weight_map,
                        size=image_shape,
                        mode="bilinear",
                        align_corners=False,
                    )
                    panels.append(self._tensor_to_uint8_gray(weight_map[0]))

            if not panels:
                continue
            canvas = torch.cat(panels, dim=1).numpy()
            data_sample = (
                batch_data_samples[sample_idx]
                if batch_data_samples is not None
                else None
            )
            base_name = self._sample_name(
                data_sample,
                fallback=f"sample_{self._test_vis_saved:06d}",
            )
            save_name = f"{self._test_vis_saved:06d}_{base_name}.png"
            cv2.imwrite(os.path.join(save_dir, save_name), canvas)
            self._test_vis_saved += 1

    def forward(
        self,
        feats_vis: Sequence[Tensor],
        feats_ir: Sequence[Tensor],
        imgs_vis: Optional[Tensor] = None,
        imgs_ir: Optional[Tensor] = None,
        batch_data_samples=None,
        data_preprocessor=None,
        align_matrix: Optional[Tensor] = None,
        align_matrix_valid: Optional[Tensor] = None,
        det_feats_vis: Optional[Sequence[Tensor]] = None,
        det_feats_ir: Optional[Sequence[Tensor]] = None,
    ) -> Tuple[Tuple[Tensor, ...], Dict[str, Tensor]]:
        if (det_feats_vis is None) != (det_feats_ir is None):
            raise ValueError(
                "det_feats_vis and det_feats_ir must either both be provided "
                "or both be None"
            )

        weighted_fused_feats = []
        weight_maps = []

        for idx, (feat_vis, feat_ir) in enumerate(zip(feats_vis, feats_ir)):
            weighted_fused, weight_map = self.fusion_blocks[idx](feat_vis, feat_ir)
            weighted_fused_feats.append(weighted_fused)
            weight_maps.append(weight_map)

        det_fused_feats = tuple(weighted_fused_feats)
        det_vis_feats = tuple(
            feats_vis if det_feats_vis is None else det_feats_vis
        )
        det_ir_feats = tuple(
            feats_ir if det_feats_ir is None else det_feats_ir
        )
        if len(det_vis_feats) != len(weighted_fused_feats) or len(
            det_ir_feats
        ) != len(weighted_fused_feats):
            raise ValueError(
                "Detection feature levels must match fused feature levels"
            )

        det_feats = []
        for idx, (det_fused, det_vis, det_ir) in enumerate(
            zip(det_fused_feats, det_vis_feats, det_ir_feats)
        ):
            if self.mode == "replace_add":
                det_feat = det_fused
            elif self.mode == "aux_only":
                det_feat = det_vis + det_ir
            else:
                det_feat = self.concat_projectors[idx](
                    torch.cat([det_fused, det_vis, det_ir], dim=1)
                )
            det_feats.append(det_feat)

        fusion_info = dict(
            weight_maps=tuple(weight_maps),
            weighted_fused_feats=tuple(weighted_fused_feats),
            supervise_indices=tuple(self.supervise_indices),
        )
        if imgs_vis is None or imgs_ir is None:
            return tuple(det_feats), fusion_info

        image_tensors = self._prepare_image_tensors(
            imgs_vis=imgs_vis,
            imgs_ir=imgs_ir,
            batch_data_samples=batch_data_samples,
            data_preprocessor=data_preprocessor,
            align_matrix=align_matrix,
            align_matrix_valid=align_matrix_valid,
        )
        fused_img = self._build_loss_proxy(
            weighted_fused_feats=weighted_fused_feats,
            image_shape=image_tensors["vis_gray"].shape[-2:],
        )
        fusion_info.update(image_tensors)
        fusion_info["fused_img"] = fused_img
        self._maybe_save_test_visualization(
            fusion_info=fusion_info,
            batch_data_samples=batch_data_samples,
        )
        return tuple(det_feats), fusion_info

    def loss(
        self,
        batch_data_samples=None,
        fusion_info: Optional[Dict[str, Tensor]] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        if self.loss_fusion is None or batch_data_samples is None:
            return {}
        if fusion_info is None or fusion_info.get("fused_img", None) is None:
            return {}

        losses = self.loss_fusion(
            fused_img=fusion_info["fused_img"],
            vis_img=fusion_info["vis_gray"],
            ir_warp=fusion_info["ir_warp"],
            valid_mask=fusion_info["valid_mask"],
            batch_data_samples=batch_data_samples,
        )
        losses["log_fusion_cfar_valid_ratio"] = fusion_info[
            "cfar_valid_ratio"
        ].detach()
        losses["log_fusion_pred_matrix_available"] = fusion_info[
            "has_pred_matrix"
        ].detach()
        losses["log_fusion_num_supervised_layers"] = fusion_info[
            "fused_img"
        ].new_tensor(float(len(self.supervise_indices))).detach()
        return losses
