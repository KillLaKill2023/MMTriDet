"""Paired files always enter as RGB, IR; annotations enter as reference, source."""

import json
from pathlib import Path

import mmcv
import numpy as np
from mmcv.transforms import BaseTransform
from mmengine.dataset import BaseDataset

from mmrotate.datasets.dvTrans import DVTs_Dataset
from mmrotate.datasets.transforms.mm_loadandtransforms import PackRGBTDetInputs
from mmrotate.registry import DATASETS, TRANSFORMS
from .paired_geometry import (disk_affine, disk_pixel_map, fit_size, modalities,
                              network_affine, pixel_map)


@DATASETS.register_module()
class DVTransDataset(BaseDataset):
    METAINFO = DVTs_Dataset.METAINFO

    def __init__(self, aux_ann_file, align_param_dir, align_direction='ir_to_rgb',
                 img_suffix='jpg', diff_thr=100, **kwargs):
        self.source, self.reference = modalities(align_direction)
        self.align_direction = align_direction
        self.aux_ann_file = aux_ann_file
        self.align_param_dir = align_param_dir
        self.img_suffix = img_suffix
        self.diff_thr = diff_thr
        super().__init__(**kwargs)

    def _labels(self, path, classes):
        instances = []
        for n, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            try:
                box = [float(v) for v in fields[:8]]
                label = classes[fields[8]]
                ignore = int(fields[9]) > self.diff_thr
                if not np.isfinite(box).all():
                    raise ValueError('nonfinite box')
            except (ValueError, KeyError, IndexError) as e:
                raise ValueError(f'Invalid label at {path}:{n}: {line}') from e
            instances.append(dict(bbox=box, bbox_label=label, ignore_flag=int(ignore)))
        return instances

    def load_data_list(self):
        root = Path(self.data_root)
        labels = dict(rgb=Path(self.ann_file), ir=root / self.aux_ann_file)
        files = {k: {p.stem for p in v.glob('*.txt')} for k, v in labels.items()}
        if not files['rgb'] or files['rgb'] != files['ir']:
            diff = sorted(files['rgb'] ^ files['ir'])[:5]
            raise ValueError(f'Empty or unpaired label directories: {labels}; unmatched: {diff}')
        for key in ('img_path', 'img_path2'):
            directory = Path(self.data_prefix[key])
            if not directory.is_dir():
                raise FileNotFoundError(f'Missing DVTrans image directory: {directory}')
            missing = files['rgb'] - {p.stem for p in directory.glob(f'*.{self.img_suffix}')}
            if missing:
                raise FileNotFoundError(f'{directory}: missing {len(missing)} labeled images; '
                                        f'first IDs: {sorted(missing)[:10]}')
        classes = {s: i for i, s in enumerate(self.metainfo['classes'])}
        records = []
        for stem in sorted(files['rgb']):
            name = f'{stem}.{self.img_suffix}'
            record = dict(img_id=stem, file_name=name, align_direction=self.align_direction,
                          reference_modality=self.reference,
                          img_path=str(Path(self.data_prefix['img_path']) / name),
                          img_path2=str(Path(self.data_prefix['img_path2']) / name),
                          instances=self._labels(labels[self.reference] / f'{stem}.txt', classes),
                          instances2=self._labels(labels[self.source] / f'{stem}.txt', classes))
            if not self.test_mode:
                path = root / self.align_param_dir / f'{stem}.json'
                try:
                    p = json.loads(path.read_text(encoding='utf-8-sig'))
                    record['disk_affine'] = disk_affine(p, self.align_direction)
                    record['param_size'] = tuple(p['output_size'])
                    record['resize_ratio'] = p.get('resize_ratio')
                except (ValueError, TypeError, KeyError, OSError) as e:
                    raise ValueError(f'{path}: {e}') from e
            records.append(record)
        return records


@TRANSFORMS.register_module()
class DVTransResize(BaseTransform):
    def __init__(self, scale=(480, 384)):
        self.scale = tuple(scale)

    def transform(self, results):
        h, w = results['img'].shape[:2]
        if results['img2'].shape[:2] != (h, w):
            raise ValueError(f"{results['img_id']}: RGB and IR image sizes differ")
        if 'disk_affine' in results:
            try:
                lift = disk_pixel_map(results['param_size'], (w, h),
                                      results.get('resize_ratio'))
            except ValueError as e:
                raise ValueError(f"{results['img_id']}: {e}") from e
            results['disk_affine'] = lift @ results['disk_affine'] @ np.linalg.inv(lift)
        nw, nh = fit_size((w, h), self.scale)
        scale = (nw / w, nh / h)
        if (nw, nh) != (w, h):
            for k in ('img', 'img2'):
                results[k] = mmcv.imresize(results[k], (nw, nh), interpolation='bilinear',
                                          backend='cv2')
            for k in ('gt_bboxes', 'gt_bboxes2'):
                if k in results:
                    results[k].rescale_(scale)
        results.update(ori_shape=(h, w), img_shape=(nh, nw), img_shape2=(nh, nw),
                       scale_factor=scale, keep_ratio=True)
        return results


@TRANSFORMS.register_module()
class PackDVTransInputs(PackRGBTDetInputs):
    def __init__(self):
        super().__init__(meta_keys=('img_id', 'img_path', 'img_path2', 'rgb_path', 'ir_path',
                                    'ori_shape', 'img_shape', 'img_shape2', 'scale_factor',
                                    'align_direction', 'reference_modality', 'trans_matrix',
                                    'flip', 'flip_direction', 'illum_weight'))

    def transform(self, results):
        rgb, ir = results['img_path'], results['img_path2']
        results.update(rgb_path=rgb, ir_path=ir)
        if results['reference_modality'] == 'ir':
            results['img_path'], results['img_path2'] = ir, rgb
        if 'disk_affine' in results:
            # Both modalities share a canvas and exactly the same augmentation.
            a = pixel_map(results['ori_shape'][::-1], results['img_shape'][::-1],
                          results.get('flip_direction') if results.get('flip') else None)
            results['trans_matrix'] = network_affine(results['disk_affine'], a, a).tolist()
        packed = super().transform(results)
        sample = packed['data_samples']
        if 'gt_bboxes2' in results:
            flags = np.array([i['ignore_flag'] for i in results['instances2']], dtype=bool)
            source = sample.gt_instances2
            sample.gt_instances2 = source[np.flatnonzero(~flags)]
            sample.ignored_instances2 = source[np.flatnonzero(flags)]
        return packed
