"""
双流数据加载器 - 支持历史数据采样（Teacher）和实时数据流（Student）

基于Role-Deconstructed Asymmetric Collaboration架构：
- Teacher模型：从历史数据采样训练，学习全局趋势和季节性模式
- Student模型：从实时数据流训练，学习本地/实时模式
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict


class DualStreamDataset(Dataset):
    """
    双流数据集：同时提供历史采样数据和实时数据
    
    对于每个batch：
    - historical_x, historical_y: 从历史数据随机采样（用于Teacher训练）
    - realtime_x, realtime_y: 按时间顺序的实时数据（用于Student训练）
    """
    
    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int,
                 historical_ratio: float = 0.7, mode: str = 'train',
                 student_ratio: float = 0.5):
        """
        Args:
            data: 完整的时间序列数据
            seq_len: 输入序列长度
            pred_len: 预测长度
            historical_ratio: 历史数据占比（用于Teacher采样）
            mode: 'train', 'val', 'test'
            student_ratio: Student数据起始位置（默认0.5，即从50%开始）
        """
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.mode = mode

        # 计算历史数据和实时数据的分界点
        total_len = len(data)
        self.historical_end = int(total_len * historical_ratio)

        # 历史数据范围（用于Teacher采样）
        # Teacher: 学习前70%的长期模式
        self.historical_data = data[:self.historical_end]

        # Student数据范围（用于Student训练）
        # Student: 学习后50%的短期模式（与Teacher有20%重叠）
        self.student_start = int(total_len * student_ratio)
        self.student_data = data[self.student_start:]

        # 实时数据范围（用于推理）
        self.realtime_data = data

        # 可用的实时数据样本数量
        self.realtime_len = len(self.realtime_data) - self.seq_len - self.pred_len + 1

        print(f"[DualStreamDataset-{mode}] Total: {total_len}, "
              f"Teacher data: [0, {self.historical_end}] ({len(self.historical_data)} samples), "
              f"Student data: [{self.student_start}, {total_len}] ({len(self.student_data)} samples), "
              f"Overlap: {max(0, self.historical_end - self.student_start)} samples")
    
    def __len__(self):
        """返回实时数据的样本数量"""
        return self.realtime_len
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """
        返回一个样本，包含：
        - historical_x, historical_y: 从Teacher数据（前70%）随机采样
        - student_x, student_y: 从Student数据（后50%）随机采样
        - realtime_x, realtime_y: 实时数据（按索引顺序，用于推理）
        """
        # 1. 实时数据（按时间顺序，用于推理）
        realtime_start = idx
        realtime_end = realtime_start + self.seq_len
        realtime_pred_end = realtime_end + self.pred_len

        realtime_x = self.realtime_data[realtime_start:realtime_end]
        realtime_y = self.realtime_data[realtime_end:realtime_pred_end]

        # 2. Teacher数据（从前70%随机采样）
        if self.mode == 'train':
            # 训练时：从历史数据随机采样
            max_historical_idx = len(self.historical_data) - self.seq_len - self.pred_len
            if max_historical_idx > 0:
                historical_idx = np.random.randint(0, max_historical_idx)
            else:
                historical_idx = 0
        else:
            # 验证/测试时：使用固定采样（保证可复现）
            max_historical_idx = len(self.historical_data) - self.seq_len - self.pred_len
            if max_historical_idx > 0:
                historical_idx = idx % max_historical_idx
            else:
                historical_idx = 0

        historical_start = historical_idx
        historical_end = historical_start + self.seq_len
        historical_pred_end = historical_end + self.pred_len

        # 确保不越界
        if historical_pred_end > len(self.historical_data):
            historical_start = len(self.historical_data) - self.seq_len - self.pred_len
            historical_end = historical_start + self.seq_len
            historical_pred_end = historical_end + self.pred_len

        historical_x = self.historical_data[historical_start:historical_end]
        historical_y = self.historical_data[historical_end:historical_pred_end]

        # 3. Student数据（从后50%随机采样）
        if self.mode == 'train':
            # 训练时：从Student数据随机采样
            max_student_idx = len(self.student_data) - self.seq_len - self.pred_len
            if max_student_idx > 0:
                student_idx = np.random.randint(0, max_student_idx)
            else:
                student_idx = 0
        else:
            # 验证/测试时：使用固定采样
            max_student_idx = len(self.student_data) - self.seq_len - self.pred_len
            if max_student_idx > 0:
                student_idx = idx % max_student_idx
            else:
                student_idx = 0

        student_start = student_idx
        student_end = student_start + self.seq_len
        student_pred_end = student_end + self.pred_len

        # 确保不越界
        if student_pred_end > len(self.student_data):
            student_start = len(self.student_data) - self.seq_len - self.pred_len
            student_end = student_start + self.seq_len
            student_pred_end = student_end + self.pred_len

        student_x = self.student_data[student_start:student_end]
        student_y = self.student_data[student_end:student_pred_end]

        return {
            'historical_x': torch.FloatTensor(historical_x),
            'historical_y': torch.FloatTensor(historical_y),
            'student_x': torch.FloatTensor(student_x),
            'student_y': torch.FloatTensor(student_y),
            'realtime_x': torch.FloatTensor(realtime_x),
            'realtime_y': torch.FloatTensor(realtime_y),
        }


class DualStreamDataLoader:
    """双流数据加载器管理器"""
    
    def __init__(self, train_data: np.ndarray, val_data: np.ndarray, test_data: np.ndarray,
                 seq_len: int, pred_len: int, batch_size: int = 32,
                 historical_ratio: float = 0.7, num_workers: int = 0):
        """
        Args:
            train_data: 训练数据
            val_data: 验证数据
            test_data: 测试数据
            seq_len: 输入序列长度
            pred_len: 预测长度
            batch_size: 批次大小
            historical_ratio: 历史数据占比
            num_workers: 数据加载线程数
        """
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.batch_size = batch_size
        self.historical_ratio = historical_ratio
        self.num_workers = num_workers
        
        # 创建数据集
        self.train_dataset = DualStreamDataset(
            train_data, seq_len, pred_len, historical_ratio, mode='train'
        )
        self.val_dataset = DualStreamDataset(
            val_data, seq_len, pred_len, historical_ratio, mode='val'
        )
        self.test_dataset = DualStreamDataset(
            test_data, seq_len, pred_len, historical_ratio, mode='test'
        )
        
        # 创建数据加载器
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False
        )
        
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False
        )
    
    def get_loaders(self) -> Dict[str, DataLoader]:
        """获取所有数据加载器"""
        return {
            'train': self.train_loader,
            'val': self.val_loader,
            'test': self.test_loader
        }


def create_dual_stream_loaders(train_data: np.ndarray, val_data: np.ndarray, 
                               test_data: np.ndarray, seq_len: int, pred_len: int,
                               batch_size: int = 32, historical_ratio: float = 0.7,
                               num_workers: int = 0) -> Dict[str, DataLoader]:
    """
    便捷函数：创建双流数据加载器
    
    Args:
        train_data: 训练数据
        val_data: 验证数据
        test_data: 测试数据
        seq_len: 输入序列长度
        pred_len: 预测长度
        batch_size: 批次大小
        historical_ratio: 历史数据占比（默认70%）
        num_workers: 数据加载线程数
    
    Returns:
        包含train/val/test的数据加载器字典
    """
    loader_manager = DualStreamDataLoader(
        train_data, val_data, test_data,
        seq_len, pred_len, batch_size,
        historical_ratio, num_workers
    )
    return loader_manager.get_loaders()


# 兼容性函数：将双流数据转换为单流数据（用于测试时）
def dual_to_single_batch(batch: Dict[str, torch.Tensor], 
                         use_realtime: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    将双流batch转换为单流batch
    
    Args:
        batch: 双流batch数据
        use_realtime: True使用实时数据，False使用历史数据
    
    Returns:
        (x, y) 元组
    """
    if use_realtime:
        return batch['realtime_x'], batch['realtime_y']
    else:
        return batch['historical_x'], batch['historical_y']

