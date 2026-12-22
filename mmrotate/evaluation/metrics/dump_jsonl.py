# Copyright (c) OpenMMLab. All rights reserved.
"""Framework-independent, original-image prediction export for offline evaluation."""

import json
import os
from pathlib import Path
import tempfile

import numpy as np
from mmengine.evaluator import BaseMetric
from mmengine.logging import print_log

from mmrotate.registry import METRICS


def _to_numpy(value):
    if hasattr(value, 'tensor'):
        value = value.tensor
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _polygons(boxes):
    boxes = _to_numpy(boxes)
    if not boxes.size:
        return np.empty((0, 8), dtype=np.float32)
    if boxes.ndim != 2 or boxes.shape[1] not in (5, 8):
        raise ValueError('JSONL export expects rotated [N,5] or quadrilateral [N,8] boxes')
    if not np.isfinite(boxes).all():
        raise ValueError('Cannot export non-finite bounding boxes')
    if boxes.shape[1] == 8:
        return boxes
    if (boxes[:, 2:4] <= 0).any():
        raise ValueError('Cannot export rotated boxes with non-positive width/height')
    import torch
    from mmrotate.structures.bbox import rbox2qbox

    tensor = torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32))
    return rbox2qbox(tensor).numpy()


def prediction_record(sample, classes):
    """Pack a normal predict(rescale=True) result without filtering or clipping."""
    if hasattr(sample, 'to_dict'):
        sample = sample.to_dict()
    meta = sample.get('metainfo', {})
    image_path = sample.get('img_path', meta.get('img_path'))
    image_id = (Path(str(image_path)).stem if image_path is not None else
                sample.get('img_id', meta.get('img_id')))
    if image_id is None or not str(image_id):
        raise ValueError('JSONL export needs img_path or img_id in prediction metainfo')
    shape = sample.get('ori_shape', meta.get('ori_shape'))
    if shape is None or len(shape) < 2:
        raise ValueError('JSONL export needs ori_shape (original height, width)')
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError('Original image dimensions must be positive')
    instances = sample['pred_instances']
    if hasattr(instances, 'to_dict'):
        instances = instances.to_dict()
    polygons = _polygons(instances['bboxes'])
    scores = _to_numpy(instances['scores']).reshape(-1)
    raw_labels = _to_numpy(instances['labels']).reshape(-1)
    if not (len(polygons) == len(scores) == len(raw_labels)):
        raise ValueError('Prediction boxes, scores and labels have different lengths')
    if (not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()
            or not np.isfinite(raw_labels).all()):
        raise ValueError('Prediction scores must be finite probabilities and labels finite integers')
    labels = raw_labels.astype(np.int64)
    if (not np.array_equal(labels, raw_labels)
            or (len(labels) and (labels.min() < 0 or labels.max() >= len(classes)))):
        raise ValueError('Prediction labels are not valid dataset class indices')
    predictions = [
        {'class': str(classes[label]), 'score': float(score),
         'polygon': [float(value) for value in polygon]}
        for label, score, polygon in zip(labels, scores, polygons)
    ]
    return dict(image_id=str(image_id), width=width, height=height,
                coordinate_space='original_image', predictions=predictions)


def write_prediction_jsonl(results, out_file_path):
    """Write one sorted record per image, replacing the destination on success."""
    output = Path(out_file_path).expanduser().resolve()
    if output.suffix.lower() != '.jsonl':
        raise ValueError('The prediction output file must end with .jsonl')
    ids = [record['image_id'] for record in results]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate image IDs in JSONL export; image stems must be unique')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=output.parent,
                prefix=output.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            for record in sorted(results, key=lambda item: item['image_id']):
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                        separators=(',', ':')) + '\n')
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return output


@METRICS.register_module()
class DumpDetectionsJSONL(BaseMetric):
    """Export model predictions alongside normal test metrics.

    One JSONL record contains image_id, width, height, coordinate_space and
    predictions [{class, score, polygon:[x1,y1,...,x4,y4]}]. Coordinates are
    original-image pixels, as returned by standard predict(rescale=True).
    There is no extra score cutoff, NMS, rounding, coordinate clipping, or GT.
    Empty images are included with predictions=[].

    BaseMetric gathers distributed results and removes sampler padding before
    compute_metrics runs on rank zero. Only one final JSONL file is written.
    """

    default_prefix = 'prediction_jsonl'

    def __init__(self, out_file_path, collect_device='cpu', prefix=None):
        super().__init__(collect_device=collect_device, prefix=prefix)
        if Path(out_file_path).suffix.lower() != '.jsonl':
            raise ValueError('The prediction output file must end with .jsonl')
        self.out_file_path = out_file_path

    def process(self, data_batch, data_samples):
        classes = (self.dataset_meta or {}).get('classes')
        if classes is None or not len(classes):
            raise ValueError('JSONL export needs dataset_meta["classes"]')
        self.results.extend(prediction_record(sample, classes) for sample in data_samples)

    def compute_metrics(self, results):
        output = write_prediction_jsonl(results, self.out_file_path)
        detections = sum(len(record['predictions']) for record in results)
        print_log(f'JSONL predictions saved to {output}: {len(results)} images, '
                  f'{detections} detections (empty images included).', logger='current')
        return {}
