from mmdet.models.utils import select_single_mlvl

from mmrotate.models.dense_heads.s2a_head import S2ARefineHead
from mmrotate.registry import MODELS


@MODELS.register_module()
class MMTriDetS2ARefineHead(S2ARefineHead):
    def predict_by_feat(self, cls_scores, bbox_preds, score_factors=None, rois=None,
                        batch_img_metas=None, cfg=None, rescale=False, with_nms=True):
        if rois is None or len(rois) != len(batch_img_metas):
            raise ValueError('Expected one set of S2A proposals per image')
        return [
            self._predict_by_feat_single(
                cls_score_list=select_single_mlvl(cls_scores, i),
                bbox_pred_list=select_single_mlvl(bbox_preds, i),
                score_factor_list=(select_single_mlvl(score_factors, i) if score_factors is not None
                                   else [None] * len(cls_scores)),
                mlvl_priors=rois[i], img_meta=meta, cfg=cfg, rescale=rescale, with_nms=with_nms)
            for i, meta in enumerate(batch_img_metas)
        ]
