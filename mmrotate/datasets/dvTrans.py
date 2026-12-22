# Copyright (c) OpenMMLab. All rights reserved.
import glob
import os.path as osp
from typing import List, Tuple
import json
import numpy as np

from mmengine.dataset import BaseDataset
from mmrotate.registry import DATASETS


@DATASETS.register_module()
class DVTs_Dataset(BaseDataset):
    METAINFO = {
        "classes": ("car", "truck", "bus", "van", "freight-car"),
        "palette": [(0, 255, 0), (255, 0, 0), (255, 255, 0), (128, 0, 128), (255, 165, 0)],
    }

    @staticmethod
    def _load_alignment_matrix(params_path: str, direction: str = "ir_to_rgb") -> List[List[float]]:

        with open(params_path, 'r') as f:
            params = json.load(f)

        M_rgb = np.array(params["rgb"]["matrix"], dtype=np.float64)  # 2x3
        M_ir = np.array(params["ir"]["matrix"], dtype=np.float64)  # 2x3

        def to_homo(m):
            return np.vstack([m, [0, 0, 1]])

        M_rgb_h = to_homo(M_rgb)
        M_ir_h = to_homo(M_ir)

        if direction == "ir_to_rgb":
            M_align_h = M_rgb_h @ np.linalg.inv(M_ir_h)
        elif direction == "rgb_to_ir":
            M_align_h = M_ir_h @ np.linalg.inv(M_rgb_h)
        else:
            raise ValueError("direction 必须是 'ir_to_rgb' 或 'rgb_to_ir'")

        M_align = M_align_h[:2, :]
        return M_align.tolist()

    def __init__(
            self,
            data_root: str = "",
            img_shape: Tuple[int, int] = (1024, 1024),
            diff_thr: int = 100,
            img_suffix: str = "jpg",
            aux_ann_file: str = "",
            align_param_dir: str = "",
            **kwargs,
    ) -> None:
        self.img_shape = img_shape
        self.diff_thr = diff_thr
        self.img_suffix = img_suffix
        self.data_root = data_root
        self.aux_ann_file = osp.join(self.data_root, aux_ann_file)


        self.align_param_dir = osp.join(self.data_root, align_param_dir)
        super().__init__(data_root=data_root, **kwargs)

    def load_data_list(self) -> List[dict]:
        cls_map = {c: i for i, c in enumerate(self.metainfo["classes"])}
        # {
        # 'car': 0,
        # 'truck': 1,
        # 'bus': 2,
        # 'van': 3,
        # 'freight-car': 4
        # }

        data_list = []

        txt_path = self.ann_file
        aux_txt_path = self.aux_ann_file

        txt_files = glob.glob(osp.join(txt_path, "*.txt"))

        if len(txt_files) == 0:
            raise ValueError("There is no txt file in " f"{txt_path}")

        for txt_file in txt_files:
            data_info = {}
            img_id = osp.split(txt_file)[1][:-4]
            data_info["img_id"] = img_id
            img_name = img_id + f".{self.img_suffix}"
            data_info["file_name"] = img_name
            data_info["img_path"] = osp.join(self.data_prefix["img_path"], img_name)
            data_info["img_path2"] = osp.join(self.data_prefix["img_path2"], img_name)

            instances = []
            with open(txt_file, "r", encoding="utf-8") as f:
                s = f.readlines()
                for si in s:
                    instance = {}
                    bbox_info = si.split()
                    instance["bbox"] = [float(i) for i in bbox_info[:8]]
                    cls_name = bbox_info[8]
                    instance["bbox_label"] = cls_map[cls_name]
                    difficulty = int(bbox_info[9])
                    if difficulty > self.diff_thr:
                        instance["ignore_flag"] = 1
                    else:
                        instance["ignore_flag"] = 0
                    instances.append(instance)
            data_info["instances"] = instances

            instances2 = []
            with open(osp.join(aux_txt_path, data_info["img_id"] + ".txt")) as f:
                s = f.readlines()
                for si in s:
                    instance = {}
                    bbox_info = si.split()
                    instance["bbox"] = [float(i) for i in bbox_info[:8]]
                    cls_name = bbox_info[8]
                    instance["bbox_label"] = cls_map[cls_name]
                    difficulty = int(bbox_info[9])
                    if difficulty > self.diff_thr:
                        instance["ignore_flag"] = 1
                    else:
                        instance["ignore_flag"] = 0
                    instances2.append(instance)
            data_info["instances2"] = instances2

            if self.align_param_dir is not None:
                param_path = osp.join(self.align_param_dir, img_id + ".json")
                if osp.exists(param_path):
                    try:
                        matrix = self._load_alignment_matrix(param_path, direction="ir_to_rgb")
                        data_info["trans_matrix"] = matrix  # 2x3 list of lists

                        with open(param_path, 'r', encoding='utf-8') as f_json:
                            params = json.load(f_json)
                            ratio = params.get("resize_ratio")
                            data_info["before_resize_ratio"] = (ratio, ratio)

                    except Exception as e:
                        print(f"Warning: failed to load alignment matrix for {img_id}: {e}")
                else:
                    print(f"Warning: alignment param file {param_path} not found, skip matrix.")
            # -------------------------------------------------

            data_list.append(data_info)

        return data_list

