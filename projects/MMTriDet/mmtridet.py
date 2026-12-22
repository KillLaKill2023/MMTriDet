from typing import Dict, List, Tuple, Union
from collections.abc import Sequence

import torch
from torch import Tensor
from mmengine.model import ModuleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.structures import DetDataSample, OptSampleList, SampleList
from mmdet.models.detectors.base import BaseDetector
from mmdet.models.utils import unpack_gt_instances

from mmrotate.registry import MODELS
from projects.dvtrans.paired_geometry import modalities


ForwardResults = Union[Dict[str, Tensor], List[DetDataSample], Tuple[Tensor], Tensor]


@MODELS.register_module()
class MMTriDet(BaseDetector):
    def __init__(
        self,
        align_direction,
        matcher: ConfigType,
        fusion_supervisor: ConfigType,
        backbone_vi: ConfigType,
        backbone_ir: ConfigType,
        neck: OptConfigType = None,
        self_prompt_enhancer: OptConfigType = None,
        self_prompt_fusion_input: str = "guided",
        bbox_head_init: OptConfigType = None,
        bbox_head_refine: List[OptConfigType] = None,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        self.source, self.reference = modalities(align_direction)
        self.align_direction = align_direction
        matcher = dict(matcher, align_direction=align_direction)
        fusion_supervisor = dict(fusion_supervisor, align_direction=align_direction)
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone_vi = MODELS.build(backbone_vi)
        self.backbone_ir = MODELS.build(backbone_ir)
        self.matcher = MODELS.build(matcher) if matcher is not None else None
        self.fusion_supervisor = (
            MODELS.build(fusion_supervisor)
            if fusion_supervisor is not None
            else None
        )
        self.self_prompt_enhancer = (
            MODELS.build(self_prompt_enhancer)
            if self_prompt_enhancer is not None
            else None
        )
        if self_prompt_fusion_input not in ("guided", "raw"):
            raise ValueError(
                "self_prompt_fusion_input must be 'guided' or 'raw', got "
                f"{self_prompt_fusion_input!r}"
            )
        self.self_prompt_fusion_input = self_prompt_fusion_input

        if neck is not None:
            self.neck = MODELS.build(neck)

        if train_cfg is not None:
            bbox_head_init.update(train_cfg=train_cfg["init"])
        bbox_head_init.update(test_cfg=test_cfg)
        self.bbox_head_init = MODELS.build(bbox_head_init)

        self.num_refine_stages = len(bbox_head_refine)
        self.bbox_head_refine = ModuleList()
        for i, refine_head in enumerate(bbox_head_refine):
            if train_cfg is not None:
                refine_head.update(train_cfg=train_cfg["refine"][i])
            refine_head.update(test_cfg=test_cfg)
            self.bbox_head_refine.append(MODELS.build(refine_head))

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    @property
    def with_neck(self) -> bool:
        return hasattr(self, "neck") and self.neck is not None

    def _scale_loss_dict(
        self,
        loss_dict: Dict[str, Tensor],
        scale: float,
        suffix: str,
    ) -> Dict[str, Tensor]:
        out = {}
        for k, v in loss_dict.items():
            new_k = f"{k}_{suffix}"
            if "loss" in k:
                if isinstance(v, Sequence):
                    out[new_k] = [item * scale for item in v]
                else:
                    out[new_k] = v * scale
            else:
                out[new_k] = v
        return out

    def forward(
        self,
        inputs: Tensor,
        inputs2: Tensor,
        data_samples: OptSampleList = None,
        mode: str = "tensor",
    ) -> ForwardResults:
        if mode == "loss":
            return self.loss(inputs, inputs2, data_samples)
        elif mode == "predict":
            return self.predict(inputs, inputs2, data_samples)
        elif mode == "tensor":
            return self._forward(inputs, inputs2, data_samples)
        else:
            raise RuntimeError(
                f'Invalid mode "{mode}". Only supports loss, predict and tensor mode'
            )

    def loss(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: SampleList,
    ) -> Union[dict, list]:
        losses = dict()

        x, auxiliary_losses = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
            return_fusion_losses=True,
        )
        losses.update(auxiliary_losses)

        if self.matcher is not None:
            losses.update(self.matcher.loss(batch_data_samples))

        outputs = unpack_gt_instances(batch_data_samples)
        (batch_gt_instances, batch_gt_instances_ignore, batch_img_metas) = outputs

        init_outs = self.bbox_head_init(x)
        init_loss_inputs = init_outs + (
            batch_gt_instances,
            batch_img_metas,
            batch_gt_instances_ignore,
        )
        init_losses_raw = self.bbox_head_init.loss_by_feat(*init_loss_inputs)
        losses.update(self._scale_loss_dict(init_losses_raw, 1.0, "init"))

        rois = self.bbox_head_init.filter_bboxes(*init_outs)

        for i in range(self.num_refine_stages):
            stage_weight = self.train_cfg.stage_loss_weights[i]

            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            refine_outs = self.bbox_head_refine[i](x_refine)

            refine_loss_inputs = refine_outs + (
                batch_gt_instances,
                batch_img_metas,
                batch_gt_instances_ignore,
            )
            refine_losses_raw = self.bbox_head_refine[i].loss_by_feat(
                *refine_loss_inputs,
                rois=rois,
            )
            losses.update(
                self._scale_loss_dict(
                    refine_losses_raw,
                    stage_weight,
                    f"refine_{i}",
                )
            )

            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(
                    *refine_outs,
                    rois=rois,
                )

        return losses

    def predict(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: SampleList,
        rescale: bool = True,
    ) -> SampleList:
        x = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
        )

        outs = self.bbox_head_init(x)
        rois = self.bbox_head_init.filter_bboxes(*outs)

        for i in range(self.num_refine_stages):
            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            outs = self.bbox_head_refine[i](x_refine)
            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(*outs, rois)

        batch_img_metas = [data_samples.metainfo for data_samples in batch_data_samples]
        predictions = self.bbox_head_refine[-1].predict_by_feat(
            *outs,
            rois=rois,
            batch_img_metas=batch_img_metas,
            rescale=rescale,
        )

        batch_data_samples = self.add_pred_to_datasample(batch_data_samples, predictions)
        return batch_data_samples

    def _forward(
        self,
        batch_inputs: Tensor,
        batch_inputs2: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[List[Tensor]]:
        x = self.extract_feat(
            batch_inputs,
            batch_inputs2,
            batch_data_samples=batch_data_samples,
        )

        outs = self.bbox_head_init(x)
        rois = self.bbox_head_init.filter_bboxes(*outs)

        for i in range(self.num_refine_stages):
            x_refine = self.bbox_head_refine[i].feature_refine(x, rois)
            outs = self.bbox_head_refine[i](x_refine)
            if i + 1 in range(self.num_refine_stages):
                rois = self.bbox_head_refine[i].refine_bboxes(*outs, rois)

        return outs

    def extract_feat(self, imgs_vi, imgs_ir, batch_data_samples=None, return_fusion_losses=False):
        if batch_data_samples is not None:
            for sample in batch_data_samples:
                if sample.metainfo.get('align_direction') != self.align_direction:
                    raise ValueError('Dataset and model alignment directions disagree')
        shapes = ([s.img_shape[:2] for s in batch_data_samples]
                  if batch_data_samples is not None else None)
        vi, ir = self.matcher(self.backbone_vi(imgs_vi), self.backbone_ir(imgs_ir),
                              batch_data_samples=batch_data_samples if self.training else None,
                              valid_shapes=shapes, canvas=imgs_vi.shape[-2:])
        losses = {}
        if return_fusion_losses:
            guided_vi, guided_ir, prompt = self.self_prompt_enhancer(vi, ir, return_prompt_info=True)
            losses.update(self.self_prompt_enhancer.loss(prompt_info=prompt,
                                                         batch_data_samples=batch_data_samples))
        else:
            guided_vi, guided_ir = self.self_prompt_enhancer(vi, ir)
        if self.self_prompt_fusion_input == 'guided':
            vi, ir, det = guided_vi, guided_ir, {}
        else:
            det = dict(det_feats_vis=guided_vi, det_feats_ir=guided_ir)
        features, proxy = self.fusion_supervisor(
            vi, ir, imgs_vis=imgs_vi, imgs_ir=imgs_ir, batch_data_samples=batch_data_samples,
            data_preprocessor=self.data_preprocessor, align_matrix=self.matcher._cached_pred_T,
            align_matrix_valid=self.matcher._cached_valid_T_f, **det)
        if return_fusion_losses:
            losses.update(self.fusion_supervisor.loss(batch_data_samples=batch_data_samples,
                                                      fusion_info=proxy))
        features = self.neck(features) if self.with_neck else features
        return (features, losses) if return_fusion_losses else features
