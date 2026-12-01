import os
import random
import sys
import numpy as np
import torch
import torch.utils.data as data
import glob
import logging
import cv2
import warnings

warnings.filterwarnings('ignore')


def find_sparse_files_val(data_dir):
    pattern = os.path.join(data_dir, "*", "YOFO_view64_sim_inter", "*.raw")
    files = glob.glob(pattern)
    files = sorted(files)
    files = [os.path.abspath(f) for f in files]

    if len(files) == 0:
        raise ValueError(f"未找到 sparse 文件: {pattern}")

    return files


# ===============================
# 读取 RAW
# ===============================
def load_raw(path, H=768, W=768):
    img = np.fromfile(path, dtype=np.float32)
    img = img.reshape(H, W)
    return img


# ===============================
# 提取角度 index
# ===============================
def get_angle_idx(path):
    # 00053.raw -> 53
    name = os.path.basename(path)
    number = int(name.replace(".raw", ""))
    return number


# ===============================
# 获取 UID
# ===============================
def get_uid(path):
    # .../train/I126327/YOFO_xxx/xxx.raw
    return path.split(os.sep)[-3]


# ===============================
# 找 remain 邻角（核心）
# ===============================
def find_remain_neighbors(sparse_path, data_dir):
    uid = get_uid(sparse_path)
    s_idx = get_angle_idx(sparse_path)

    remain_dir = os.path.join(data_dir, uid, "YOFO_remain_view64")

    remain_files = sorted(glob.glob(os.path.join(remain_dir, "*.raw")))

    if len(remain_files) == 0:
        raise ValueError(f"{remain_dir} 为空！请先生成 YOFO_remain_view64")

    remain_indices = [get_angle_idx(p) for p in remain_files]

    lower = None
    upper = None

    for i in range(len(remain_indices) - 1):
        if remain_indices[i] <= s_idx <= remain_indices[i + 1]:
            lower = remain_files[i]
            upper = remain_files[i + 1]
            break

    # ===== 边界保护 =====
    if lower is None:
        lower = remain_files[0]
    if upper is None:
        upper = remain_files[-1]

    return lower, upper




class ValDataset(data.Dataset):

    def __init__(self, data_path_val):
        super().__init__()

        self.data_dir = data_path_val   # 直接用传进来的路径
        self.sparse_paths = find_sparse_files_val(self.data_dir)
        logging.info(f"加载 sparse 数量: {len(self.sparse_paths)}")

    def __len__(self):
        return len(self.sparse_paths)

    def __getitem__(self, index):
        
        sparse_path = self.sparse_paths[index]

        save_path = sparse_path.replace(
            "YOFO_view64_sim_inter",
            "offsetflow_view64_pro_result_old"
        )

        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)

        dense_path = sparse_path.replace(
            "YOFO_view64_sim_inter",
            "YOFO_raw_sim"
        )

        lower_path, upper_path = find_remain_neighbors(
            sparse_path, self.data_dir
        )
      
        sparse_img = load_raw(sparse_path)
        dense_img = load_raw(dense_path)

        lower_img = load_raw(lower_path)
        upper_img = load_raw(upper_path)

        sparse_img[sparse_img < 0] = 0
        dense_img[dense_img < 0] = 0
        lower_img[lower_img < 0] = 0
        upper_img[upper_img < 0] = 0

        LQ = np.ascontiguousarray(np.expand_dims(sparse_img, 0)).astype(np.float32)
        GT = np.ascontiguousarray(np.expand_dims(dense_img, 0)).astype(np.float32)
        lower_img = np.ascontiguousarray(np.expand_dims(lower_img, 0)).astype(np.float32)
        upper_img = np.ascontiguousarray(np.expand_dims(upper_img, 0)).astype(np.float32)
        s_idx = torch.tensor(get_angle_idx(sparse_path), dtype=torch.float32)
        l_idx = torch.tensor(get_angle_idx(lower_path), dtype=torch.float32)
        u_idx = torch.tensor(get_angle_idx(upper_path), dtype=torch.float32)

        return GT, LQ, lower_img, upper_img, s_idx, l_idx, u_idx, save_path




        