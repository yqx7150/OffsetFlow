import os
import random
import sys
import numpy as np
import torch
import torch.utils.data as data
import glob
import logging
import cv2
import h5py
from build_gemotry_test import initialization, build_gemotry
from scipy.interpolate import interp1d
import odl

param = initialization()
ray_trafo = build_gemotry(param) # 构建正投影算子

mask_path = "/home/lqg1/code_8T/ZZK/MAR_DATA/Syn_ori/val_mar_mask"

try:
    sys.path.append("..")
    import data.util as util
except ImportError:
    pass


def print_h5_keys(h5_file_path):
    """打印H5文件中所有的key（数据集和群组）"""
    with h5py.File(h5_file_path, "r") as f:  # 只读模式打开文件
        # 获取所有顶层key，返回一个可迭代对象，转换为列表便于查看
        all_keys = list(f.keys())
        print(f"H5文件 {h5_file_path} 中的所有key：")
        for key in all_keys:
            # 判断该key是数据集（Dataset）还是群组（Group）
            if isinstance(f[key], h5py.Dataset):
                print(f"  - 数据集（Dataset）: {key}")
            elif isinstance(f[key], h5py.Group):
                print(f"  - 群组（Group）: {key}")
                # 若群组内还有子key，可递归打印（可选）
                print(f"    子key: {list(f[key].keys())}")


def find_h5_files(data_dir):
    """查找 data_dir/*/ 路径下的所有.raw文件"""
    if not os.path.isdir(data_dir):
        logging.error(f"目录 '{data_dir}' 不存在")
        return []
    
    # 路径模式：data_dir/任意子文件夹/*.h5
    pattern = os.path.join(data_dir, "*", "*.h5")
    mask_raw_files = glob.glob(pattern)
    
    # 转换为绝对路径并排序
    mask_raw_files = [os.path.abspath(file) for file in mask_raw_files]
    mask_raw_files.sort()
    
    return mask_raw_files


def read_h5_image(h5_file_path, dataset_key):
    """
    读取H5文件中的图像数据
    :param h5_file_path: H5文件的完整路径（如 "./uid123/image.h5"）
    :param dataset_key: H5文件中存储图像数据的数据集名称（需根据实际情况修改）
    :return: 图像的NumPy数组（形状通常为 [高, 宽, 通道]）
    """
    with h5py.File(h5_file_path, "r") as f:
    
        if dataset_key not in f:
            raise ValueError(f"H5文件中未找到数据集 {dataset_key}，请检查键名")
        
        image_array = f[dataset_key][()]  # 读取数据集为NumPy数组
        # print(f"图像数组形状：{image_array.shape}（高×宽×通道）")
        return image_array


def linear_interpolation_mar_2d(sinogram, metal_mask=None, interpolation_method='linear'):
    
    n_angles, n_detectors = sinogram.shape
    
    # 创建输出数组
    corrected_sinogram = sinogram.copy()

    metal_mask = np.asarray(metal_mask, dtype=bool)
    
    # 对每个投影角度进行处理
    for angle_idx in range(n_angles):
        # 获取当前角度的投影
        projection = sinogram[angle_idx, :]
        
        # 获取当前角度的金属掩码
        metal_indices = np.where(metal_mask[angle_idx, :])[0]
        
        # 如果没有金属，跳过
        if len(metal_indices) == 0:
            continue
        
        # 标记所有金属区域
        is_metal = metal_mask[angle_idx, :]
        
        # 获取非金属区域的索引
        non_metal_indices = np.where(~is_metal)[0]
        
        # 准备插值
        x = non_metal_indices
        y = projection[non_metal_indices]
        
        # 创建插值函数
        if interpolation_method == 'linear':
            interp_func = interp1d(x, y, kind='linear', 
                                   bounds_error=False, fill_value='extrapolate')
        elif interpolation_method == 'nearest':
            interp_func = interp1d(x, y, kind='nearest',
                                   bounds_error=False, fill_value='extrapolate')
        else:
            raise ValueError("插值方法必须是'linear'或'nearest'")
        
        # 对所有金属区域进行插值
        all_indices = np.arange(n_detectors)
        interpolated_values = interp_func(all_indices)
        
        # 用插值值替换金属区域
        corrected_sinogram[angle_idx, is_metal] = interpolated_values[is_metal]
    
    return corrected_sinogram


class TestDataset(data.Dataset):

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.data_dir = opt["dataroot_GT"] # 从配置中读取GT数据的根目录
        self.img_paths = find_h5_files(self.data_dir)
        if not self.img_paths:
            raise ValueError(f"在 {self.data_dir}/*/ 下未找到任何.h5文件，请检查路径是否正确")
        logging.info(f"成功加载 {len(self.img_paths)} 个.raw文件（来自 {self.data_dir}/*/）")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):

        # 加载.raw文件（需根据实际数据格式调整读取方式）
        data_path = self.img_paths[index]  # 金属数据路径

        dir_part, file_part = os.path.split(data_path)  # dir_part是最后一级目录的上级路径，file_part是0.h5
        last_dir = os.path.basename(dir_part)
        data_name = os.path.join(last_dir, file_part)

        parent_dir = os.path.dirname(data_path)
        new_parent_dir = parent_dir.replace("val_mar", "val_mar_gt") 
        gt_h5_path = os.path.join(new_parent_dir, "gt.h5") # GT数据路径

        gt_sino_data = read_h5_image(gt_h5_path, dataset_key="poly_sinogram") # GT
        mar_sino_data = read_h5_image(data_path, dataset_key="ma_sinogram") # GT
        mar_mask_data = read_h5_image(data_path, dataset_key="metal_trace") # GT

        # param = initialization()
        # ray_trafo = build_gemotry(param) 
        # fbp_op = odl.tomo.fbp_op(ray_trafo, filter_type='Ram-Lak')  
        # result_image = np.asarray(fbp_op(mar_sino_data)) 
        # cv2.imwrite("result_image.png", 255*result_image/result_image.max())

        #提取掩码
        # filename = os.path.basename(data_path)  # 结果："76.h5"
        # name_without_ext = os.path.splitext(filename)[0]  # 结果："76"
        # num = int(name_without_ext)
        # mar_mask_path = os.path.join(mask_path, str(num) + ".raw")
        # M512 = np.fromfile(mar_mask_path, dtype=np.float32).reshape((512, 512))  # 需替换路径、dtype和shape为实际值
        # mask = cv2.resize(M512, (416, 416), interpolation=cv2.INTER_LINEAR)
        # img_mask = (1-mask).astype(np.float32) 

        T_mask_trace = 1-mar_mask_data
        GT = gt_sino_data
        LQ = mar_sino_data * T_mask_trace
        LI = linear_interpolation_mar_2d(
            mar_sino_data, mar_mask_data, interpolation_method='linear'
        )
        
        GT = GT.astype(np.float32) 
        LQ = LQ.astype(np.float32) 
        LI = LI.astype(np.float32) 
        MASK = mar_mask_data.astype(np.float32)
        # img_mask = img_mask.astype(np.float32)

        GT = GT[:, :-1]  # 所有行，除最后一列的所有列
        LQ = LQ[:, :-1]
        LI = LI[:, :-1]
        MASK = MASK[:, :-1]

        # cv2.imwrite("GT.png", 255*GT/GT.max())
        # cv2.imwrite("LQ.png", 255*LQ/LQ.max())
        # cv2.imwrite("LI.png", 255*LI/LI.max())
        # cv2.imwrite("mask.png", 255*MASK/MASK.max())
        # cv2.imwrite("img_mask.png", 255*img_mask/img_mask.max())

        GT = np.ascontiguousarray(np.expand_dims(GT, axis=0))
        LQ = np.ascontiguousarray(np.expand_dims(LQ, axis=0))
        LI = np.ascontiguousarray(np.expand_dims(LI, axis=0))
        MASK = np.ascontiguousarray(np.expand_dims(MASK, axis=0))

        return {"data_name": data_name, "LQ": LQ, "GT": GT, "LI": LI, "sino_mask": MASK}

  