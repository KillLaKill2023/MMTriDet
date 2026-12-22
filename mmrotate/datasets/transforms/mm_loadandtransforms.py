import mmcv
import numpy as np
import copy
import torch
from mmcv.transforms import LoadImageFromFile
from mmcv.transforms import to_tensor
from mmcv.transforms import LoadAnnotations as MMCV_LoadAnnotations
import mmengine.fileio as fileio
from mmengine.structures import InstanceData

from mmdet.structures.bbox import get_box_type, BaseBoxes
from mmdet.structures.bbox.box_type import autocast_box_type
from mmdet.structures import DetDataSample
from mmdet.datasets.transforms import RandomFlip, Resize
from mmdet.datasets.transforms.formatting import PackDetInputs
from mmcv.transforms import BaseTransform
from mmrotate.registry import TRANSFORMS




import os
import cv2
import numpy as np


@TRANSFORMS.register_module()
class LoadRGBTImageFromFile(LoadImageFromFile):
    def transform(self, results: dict) -> dict:
        filename = results["img_path"]
        filename2 = results["img_path2"]
        try:
            if self.file_client_args is not None:
                file_client = fileio.FileClient.infer_client(self.file_client_args, filename)
                file_client2 = fileio.FileClient.infer_client(self.file_client_args, filename2)
                img_bytes = file_client.get(filename)
                img_bytes2 = file_client2.get(filename2)
            else:
                img_bytes = fileio.get(filename, backend_args=self.backend_args)
                img_bytes2 = fileio.get(filename2, backend_args=self.backend_args)
            img = mmcv.imfrombytes(img_bytes, flag=self.color_type, backend=self.imdecode_backend)
            img2 = mmcv.imfrombytes(img_bytes2, flag=self.color_type, backend=self.imdecode_backend)
        except Exception as e:
            if self.ignore_empty:
                return None
            else:
                raise e

        if self.to_float32:
            img = img.astype(np.float32)
            img2 = img2.astype(np.float32)

        results["img"] = img  # ir
        results["img2"] = img2  # vi
        results["img_shape"] = img.shape[:2]
        results["ori_shape"] = img.shape[:2]
        results["scale_factor"] = (1, 1)
        return results


@TRANSFORMS.register_module()
class LoadRGBTAnnotations(MMCV_LoadAnnotations):
    def __init__(
        self,
        with_mask: bool = False,
        poly2mask: bool = True,
        box_type: str = "hbox",
        # use for semseg
        reduce_zero_label: bool = False,
        ignore_index: int = 255,
        **kwargs,
    ) -> None:
        super(LoadRGBTAnnotations, self).__init__(**kwargs)
        self.with_mask = with_mask
        self.poly2mask = poly2mask
        self.box_type = box_type
        self.reduce_zero_label = reduce_zero_label
        self.ignore_index = ignore_index

    def _load_bboxes(self, results: dict) -> None:
        gt_bboxes = []
        gt_bboxes2 = []
        gt_ignore_flags = []
        for instance in results.get("instances", []):
            gt_bboxes.append(instance["bbox"])
            gt_ignore_flags.append(instance["ignore_flag"])

        for instance2 in results.get("instances2", []):
            gt_bboxes2.append(instance2["bbox"])

        if self.box_type is None:
            results["gt_bboxes"] = np.array(gt_bboxes, dtype=np.float32).reshape((-1, 4))
            results["gt_bboxes2"] = np.array(gt_bboxes2, dtype=np.float32).reshape((-1, 4))
        else:
            _, box_type_cls = get_box_type(self.box_type)
            results["gt_bboxes"] = box_type_cls(gt_bboxes, dtype=torch.float32)
            results["gt_bboxes2"] = box_type_cls(gt_bboxes2, dtype=torch.float32)
        results["gt_ignore_flags"] = np.array(gt_ignore_flags, dtype=bool)

    def _load_labels(self, results: dict) -> None:
        gt_bboxes_labels = []
        gt_bboxes_labels2 = []
        for instance in results.get("instances", []):
            gt_bboxes_labels.append(instance["bbox_label"])
        for instance2 in results.get("instances2", []):
            gt_bboxes_labels2.append(instance2["bbox_label"])
        results["gt_bboxes_labels"] = np.array(gt_bboxes_labels, dtype=np.int64)
        results["gt_bboxes_labels2"] = np.array(gt_bboxes_labels2, dtype=np.int64)


@TRANSFORMS.register_module()
class ResizeRGBT(Resize):
    def _resize_img(self, results: dict) -> None:
        """Resize images with ``results['scale']``."""
        if results.get("img", None) is not None:
            if self.keep_ratio:
                img, scale_factor = mmcv.imrescale(
                    results["img"],
                    results["scale"],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend,
                )
                # the w_scale and h_scale has minor difference
                # a real fix should be done in the mmcv.imrescale in the future
                new_h, new_w = img.shape[:2]
                h, w = results["img"].shape[:2]
                w_scale = new_w / w
                h_scale = new_h / h
            else:
                img, w_scale, h_scale = mmcv.imresize(
                    results["img"],
                    results["scale"],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend,
                )

            results["img"] = img
            results["img_shape"] = img.shape[:2]
            results["scale_factor"] = (w_scale, h_scale)
            results["keep_ratio"] = self.keep_ratio

        if results.get("img2", None) is not None:
            if self.keep_ratio:
                img2, _ = mmcv.imrescale(
                    results["img2"],
                    results["scale"],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend,
                )
            else:
                img2, _, _ = mmcv.imresize(
                    results["img2"],
                    results["scale"],
                    interpolation=self.interpolation,
                    return_scale=True,
                    backend=self.backend,
                )
            results["img2"] = img2

    def _resize_bboxes(self, results: dict) -> None:
        """Resize bounding boxes with ``results['scale_factor']``."""
        if results.get("gt_bboxes", None) is not None:
            results["gt_bboxes"].rescale_(results["scale_factor"])
            if self.clip_object_border:
                results["gt_bboxes"].clip_(results["img_shape"])

        if results.get("gt_bboxes2", None) is not None:
            results["gt_bboxes2"].rescale_(results["scale_factor"])
            if self.clip_object_border:
                results["gt_bboxes2"].clip_(results["img_shape"])



@TRANSFORMS.register_module()
class RandomFlipRGBT(RandomFlip):
    @autocast_box_type()
    def _flip(self, results: dict) -> None:
        """Flip images, bounding boxes, and semantic segmentation map."""
        # flip image
        results["img"] = mmcv.imflip(results["img"], direction=results["flip_direction"])
        results["img2"] = mmcv.imflip(results["img2"], direction=results["flip_direction"])

        img_shape = results["img"].shape[:2]

        # flip bboxes
        if results.get("gt_bboxes", None) is not None:
            results["gt_bboxes"].flip_(img_shape, results["flip_direction"])
            # results["gt_bboxes"].regularize_boxes(self.angle_version)

        # flip bboxes
        if results.get("gt_bboxes2", None) is not None:
            results["gt_bboxes2"].flip_(img_shape, results["flip_direction"])

        # flip masks
        if results.get("gt_masks", None) is not None:
            results["gt_masks"] = results["gt_masks"].flip(results["flip_direction"])

        # flip segs
        if results.get("gt_seg_map", None) is not None:
            results["gt_seg_map"] = mmcv.imflip(results["gt_seg_map"], direction=results["flip_direction"])

        self._record_homography_matrix(results)


@TRANSFORMS.register_module()
class PackRGBTDetInputs(PackDetInputs):
    mapping_table = {
        "gt_bboxes": "bboxes",
        "gt_bboxes_labels": "labels",
        "gt_bboxes2": "bboxes",
        "gt_bboxes_labels2": "labels",
        "gt_masks": "masks",
    }

    def __init__(
        self,
        meta_keys=(
            "img_id",
            "img_path",
            "img_path2",
            "ori_shape",
            "img_shape",
            "scale_factor",
            "flip",
            "flip_direction",
        ),
    ):
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        packed_results = dict()
        if "img" in results:
            img = results["img"]
            if len(img.shape) < 3:
                img = np.expand_dims(img, -1)
            if not img.flags.c_contiguous:
                img = np.ascontiguousarray(img.transpose(2, 0, 1))
                img = to_tensor(img)
            else:
                img = to_tensor(img).permute(2, 0, 1).contiguous()

            packed_results["inputs"] = img

        if "img2" in results:
            img2 = results["img2"]
            if len(img2.shape) < 3:
                img2 = np.expand_dims(img2, -1)
            if not img2.flags.c_contiguous:
                img2 = np.ascontiguousarray(img2.transpose(2, 0, 1))
                img2 = to_tensor(img2)
            else:
                img2 = to_tensor(img2).permute(2, 0, 1).contiguous()

            packed_results["inputs2"] = img2

        if "gt_ignore_flags" in results:
            valid_idx = np.where(results["gt_ignore_flags"] == 0)[0]
            ignore_idx = np.where(results["gt_ignore_flags"] == 1)[0]

        data_sample = DetDataSample()
        instance_data = InstanceData()
        instance_data2 = InstanceData()
        ignore_instance_data = InstanceData()

        for key in self.mapping_table.keys():
            if key not in results:
                continue
            if key == "gt_masks" or isinstance(results[key], BaseBoxes):
                if "gt_ignore_flags" in results:
                    if key.endswith("2"):
                        instance_data2[self.mapping_table[key]] = results[key]
                    else:
                        instance_data[self.mapping_table[key]] = results[key][valid_idx]
                        ignore_instance_data[self.mapping_table[key]] = results[key][ignore_idx]
                else:
                    instance_data[self.mapping_table[key]] = results[key]
            else:
                if "gt_ignore_flags" in results:
                    if key.endswith("2"):
                        instance_data2[self.mapping_table[key]] = to_tensor(results[key])
                    else:
                        instance_data[self.mapping_table[key]] = to_tensor(results[key][valid_idx])
                        ignore_instance_data[self.mapping_table[key]] = to_tensor(results[key][ignore_idx])
                else:
                    instance_data[self.mapping_table[key]] = to_tensor(results[key])

        data_sample.gt_instances = instance_data
        data_sample.gt_instances2 = instance_data2
        data_sample.ignored_instances = ignore_instance_data

        if "proposals" in results:
            proposals = InstanceData(
                bboxes=to_tensor(results["proposals"]),
                scores=to_tensor(results["proposals_scores"]),
            )
            data_sample.proposals = proposals

        img_meta = {}
        for key in self.meta_keys:
            if key in results:
                assert key in results, f"`{key}` is not found in `results`, " f"the valid keys are {list(results)}."
                img_meta[key] = results[key]

        data_sample.set_metainfo(img_meta)
        packed_results["data_samples"] = data_sample

        return packed_results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f"(meta_keys={self.meta_keys})"
        return repr_str


@TRANSFORMS.register_module()
class UpdateRGBTAlignMatrix(BaseTransform):
    def __init__(self,
                 matrix_key='trans_matrix',
                 flip_key='flip',
                 flip_direction_key='flip_direction',
                 out_matrix_key=None,
                 direction='rgb_to_ir'):
        self.matrix_key = matrix_key
        self.scale_factor_key = 'before_resize_ratio'
        self.flip_key = flip_key
        self.flip_direction_key = flip_direction_key
        self.out_matrix_key = out_matrix_key or matrix_key
        self.direction = direction

    def transform(self, results: dict) -> dict:
        if self.matrix_key not in results:
            return results

        M = np.array(results[self.matrix_key], dtype=np.float32)
        if M.shape == (2, 3):
            H_M = np.vstack([M, [0, 0, 1]])  # 3x3
        elif M.shape == (3, 3):
            H_M = M.copy()
        else:
            raise ValueError(f"Invalid matrix shape: {M.shape}")

        scale_factor = results.get(self.scale_factor_key)

        sx, sy = scale_factor

        H_rgb = np.array([[sx, 0, 0],
                          [0, sy, 0],
                          [0, 0, 1]], dtype=np.float32)
        H_ir = H_rgb.copy()
        # S_ir * M * S_rgb^-1
        H_M = H_ir @ H_M @ np.linalg.inv(H_rgb)

        if results.get(self.flip_key, False):
            flip_dir = results.get(self.flip_direction_key, 'horizontal')

            h, w = results['img_shape'][:2]

            if flip_dir == 'horizontal':
                H_flip = np.array([[-1, 0, w],
                                   [0, 1, 0],
                                   [0, 0, 1]], dtype=np.float32)
            elif flip_dir == 'vertical':
                H_flip = np.array([[1, 0, 0],
                                   [0, -1, h],
                                   [0, 0, 1]], dtype=np.float32)
            elif flip_dir == 'diagonal':
                H_flip = np.array([[-1, 0, w],
                                   [0, -1, h],
                                   [0, 0, 1]], dtype=np.float32)
            else:
                H_flip = None

            if H_flip is not None:

                H_M = H_flip @ H_M @ np.linalg.inv(H_flip)

        if M.shape == (2, 3):
            M_updated = H_M[:2, :]
        else:
            M_updated = H_M

        results[self.out_matrix_key] = M_updated
        return results



@TRANSFORMS.register_module()
class UpdateRGBTAlignMatrix_ir2RGB(BaseTransform):
    def __init__(self,
                 matrix_key='trans_matrix',
                 flip_key='flip',
                 flip_direction_key='flip_direction',
                 out_matrix_key=None,
                 direction='ir_to_RGB'):
        self.matrix_key = matrix_key
        self.scale_factor_key = 'before_resize_ratio'
        self.flip_key = flip_key
        self.flip_direction_key = flip_direction_key
        self.out_matrix_key = out_matrix_key or matrix_key
        self.direction = direction

    def transform(self, results: dict) -> dict:

        if self.matrix_key not in results:
            return results

        M = np.array(results[self.matrix_key], dtype=np.float32)
        if M.shape == (2, 3):
            H_M = np.vstack([M, [0, 0, 1]])  # 3x3
        elif M.shape == (3, 3):
            H_M = M.copy()
        else:
            raise ValueError(f"Invalid matrix shape: {M.shape}")

        scale_factor = results.get(self.scale_factor_key)

        sx, sy = scale_factor

        H_ir = np.array([[sx, 0, 0],
                          [0, sy, 0],
                          [0, 0, 1]], dtype=np.float32)
        H_rgb = H_ir.copy()

        H_M = H_rgb @ H_M @ np.linalg.inv(H_ir)

        if results.get(self.flip_key, False):
            flip_dir = results.get(self.flip_direction_key, 'horizontal')
            h, w = results['img_shape'][:2]

            if flip_dir == 'horizontal':
                H_flip = np.array([[-1, 0, w],
                                   [0, 1, 0],
                                   [0, 0, 1]], dtype=np.float32)
            elif flip_dir == 'vertical':
                H_flip = np.array([[1, 0, 0],
                                   [0, -1, h],
                                   [0, 0, 1]], dtype=np.float32)
            elif flip_dir == 'diagonal':
                H_flip = np.array([[-1, 0, w],
                                   [0, -1, h],
                                   [0, 0, 1]], dtype=np.float32)
            else:
                H_flip = None

            if H_flip is not None:

                H_M = H_flip @ H_M @ np.linalg.inv(H_flip)

        if M.shape == (2, 3):
            M_updated = H_M[:2, :]
        else:
            M_updated = H_M

        results[self.out_matrix_key] = M_updated
        return results

@TRANSFORMS.register_module()
class UpdateMatrix(BaseTransform):

    def __init__(
        self,
        matrix_key='trans_matrix',
        out_matrix_key=None,
        direction='ir_to_rgb',
        scale_factor_key='before_resize_ratio',
        rgb_scale_factor_key=None,
        ir_scale_factor_key=None,
        flip_key='flip',
        flip_direction_key='flip_direction',
        img_shape_key='img_shape',
        img2_shape_key='img2_shape',
    ):
        self.matrix_key = matrix_key
        self.out_matrix_key = out_matrix_key or matrix_key

        assert direction in ['ir_to_rgb', 'rgb_to_ir'], \
            "direction 必须是 'ir_to_rgb' 或 'rgb_to_ir'"
        self.direction = direction

        self.scale_factor_key = scale_factor_key

        self.rgb_scale_factor_key = rgb_scale_factor_key
        self.ir_scale_factor_key = ir_scale_factor_key

        self.flip_key = flip_key
        self.flip_direction_key = flip_direction_key

        self.img_shape_key = img_shape_key
        self.img2_shape_key = img2_shape_key

    @staticmethod
    def _to_homo_matrix(M):
        M = np.array(M, dtype=np.float32)

        if M.shape == (2, 3):
            return np.vstack([M, [0.0, 0.0, 1.0]]).astype(np.float32), (2, 3)

        if M.shape == (3, 3):
            return M.copy().astype(np.float32), (3, 3)

        raise ValueError(f"Invalid matrix shape: {M.shape}")

    @staticmethod
    def _parse_scale_factor(scale_factor):

        if scale_factor is None:
            return 1.0, 1.0

        if isinstance(scale_factor, (int, float)):
            return float(scale_factor), float(scale_factor)

        if isinstance(scale_factor, np.ndarray):
            scale_factor = scale_factor.tolist()

        if isinstance(scale_factor, (tuple, list)):
            if len(scale_factor) == 2:
                return float(scale_factor[0]), float(scale_factor[1])
            if len(scale_factor) >= 4:
                return float(scale_factor[0]), float(scale_factor[1])

        raise ValueError(f"Invalid scale_factor: {scale_factor}")

    @staticmethod
    def _make_scale_matrix(scale_factor):
        sx, sy = UpdateMatrix._parse_scale_factor(scale_factor)
        return np.array([
            [sx, 0.0, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)

    @staticmethod
    def _make_flip_matrix(img_shape, flip_direction):

        h, w = img_shape[:2]

        if flip_direction == 'horizontal':
            return np.array([
                [-1.0, 0.0, float(w)],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        if flip_direction == 'vertical':
            return np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, float(h)],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        if flip_direction == 'diagonal':
            return np.array([
                [-1.0, 0.0, float(w)],
                [0.0, -1.0, float(h)],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

        raise ValueError(f"Unsupported flip_direction: {flip_direction}")

    def _get_rgb_scale_matrix(self, results):
        if self.rgb_scale_factor_key is not None:
            scale_factor = results.get(self.rgb_scale_factor_key, None)
        else:
            scale_factor = results.get(self.scale_factor_key, None)

        return self._make_scale_matrix(scale_factor)

    def _get_ir_scale_matrix(self, results):
        if self.ir_scale_factor_key is not None:
            scale_factor = results.get(self.ir_scale_factor_key, None)
        else:
            scale_factor = results.get(self.scale_factor_key, None)

        return self._make_scale_matrix(scale_factor)

    def _get_rgb_flip_matrix(self, results):
        img_shape = results[self.img_shape_key]
        flip_direction = results.get(self.flip_direction_key, 'horizontal')
        return self._make_flip_matrix(img_shape, flip_direction)

    def _get_ir_flip_matrix(self, results):
        img2_shape = results.get(self.img2_shape_key, results[self.img_shape_key])
        flip_direction = results.get(self.flip_direction_key, 'horizontal')
        return self._make_flip_matrix(img2_shape, flip_direction)

    def transform(self, results: dict) -> dict:
        if self.matrix_key not in results:
            return results

        H_M, original_shape = self._to_homo_matrix(results[self.matrix_key])

        H_rgb_scale = self._get_rgb_scale_matrix(results)
        H_ir_scale = self._get_ir_scale_matrix(results)

        if self.direction == 'ir_to_rgb':
            H_M = H_rgb_scale @ H_M @ np.linalg.inv(H_ir_scale)

        elif self.direction == 'rgb_to_ir':
            H_M = H_ir_scale @ H_M @ np.linalg.inv(H_rgb_scale)

        if results.get(self.flip_key, False):
            H_rgb_flip = self._get_rgb_flip_matrix(results)
            H_ir_flip = self._get_ir_flip_matrix(results)

            if self.direction == 'ir_to_rgb':
                H_M = H_rgb_flip @ H_M @ np.linalg.inv(H_ir_flip)

            elif self.direction == 'rgb_to_ir':
                H_M = H_ir_flip @ H_M @ np.linalg.inv(H_rgb_flip)

        if original_shape == (2, 3):
            M_updated = H_M[:2, :]
        else:
            M_updated = H_M

        results[self.out_matrix_key] = M_updated.astype(np.float32)

        return results




@TRANSFORMS.register_module()
class DebugAndSaveRGBT(BaseTransform):

    def __init__(self, save_dir='debug_rgbt_output'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        self.counter = 0

    def transform(self, results):
        img_rgb = results.get('img2')
        img_t = results.get('img')
        matrix = results.get('trans_matrix')

        img_path = results.get('img_path', f'{self.counter:05d}')
        base_name = os.path.basename(img_path).split('.')[0]
        if not base_name:
            base_name = f'{self.counter:05d}'

        if img_rgb is not None:
            cv2.imwrite(os.path.join(self.save_dir, f"{base_name}_t.jpg"), img_rgb)
        if img_t is not None:
            cv2.imwrite(os.path.join(self.save_dir, f"{base_name}_rgb.jpg"), img_t)

        if matrix is not None:
            np.savetxt(os.path.join(self.save_dir, f"{base_name}_matrix.txt"), matrix, fmt='%.6f')

            if img_rgb is not None and img_t is not None:
                h, w = img_t.shape[:2]

                if matrix.shape == (3, 3):
                    warped_rgb = cv2.warpPerspective(img_rgb, matrix, (w, h))
                elif matrix.shape == (2, 3):
                    warped_rgb = cv2.warpAffine(img_rgb, matrix, (w, h))
                else:
                    warped_rgb = None

                if warped_rgb is not None:
                    if len(img_t.shape) == 2 or img_t.shape[2] == 1:
                        img_t_color = cv2.cvtColor(img_t, cv2.COLOR_GRAY2BGR)
                    else:
                        img_t_color = img_t

                    blended = cv2.addWeighted(warped_rgb, 0.5, img_t_color, 0.5, 0)
                    cv2.imwrite(os.path.join(self.save_dir, f"{base_name}_blended.jpg"), blended)

        self.counter += 1

        return results


@TRANSFORMS.register_module()
class GenerateIlluminationWeight(BaseTransform):
    def __init__(self, img_key='img', out_key='illum_weight'):
        self.img_key = img_key
        self.out_key = out_key

    def transform(self, results: dict) -> dict:
        img = results[self.img_key]
        illum_weight = float(img.mean() / 255.0)
        results[self.out_key] = illum_weight

        return results
