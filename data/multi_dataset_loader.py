"""
多数据集数据加载器
支持8个不同数据集的联邦学习
"""
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from config.multi_dataset_config import MultiDatasetFederatedConfig, DatasetConfig


class TimeSeriesDataset(Dataset):
    """时间序列数据集"""
    
    def __init__(self, data: np.ndarray, seq_len: int, pred_len: int):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        
    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1
    
    def __getitem__(self, idx):
        seq_x = self.data[idx:idx + self.seq_len]
        seq_y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return torch.FloatTensor(seq_x), torch.FloatTensor(seq_y)


class MultiDatasetLoader:
    """多数据集加载器"""
    
    def __init__(self, config: MultiDatasetFederatedConfig):
        self.config = config
        self.scalers = {}  # 每个数据集的标准化器
        self.datasets_info = {}  # 数据集信息
        
    def load_single_dataset(self, dataset_config: DatasetConfig) -> Tuple[np.ndarray, StandardScaler]:
        """加载单个数据集 - 返回原始数据，scaler将在分割后fit"""
        file_path = os.path.join(self.config.data_root, dataset_config.file_path)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        # 读取CSV文件
        df = pd.read_csv(file_path)

        # 处理时间列
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            df = df.drop('date', axis=1)
        elif df.columns[0] in ['date', 'timestamp', 'time']:
            df[df.columns[0]] = pd.to_datetime(df[df.columns[0]])
            df = df.sort_values(df.columns[0])
            df = df.drop(df.columns[0], axis=1)

        # 转换为数值类型
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # 处理缺失值
        df = df.fillna(method='ffill').fillna(method='bfill')

        # 转换为numpy数组
        data = df.values.astype(np.float32)

        print(f"Loaded {dataset_config.name}: shape={data.shape}")

        # 返回原始数据，scaler将在分割后创建
        return data, None
    
    def create_train_val_test_split(self, data: np.ndarray,
                                   dataset_config: DatasetConfig,
                                   seq_len: int = 96) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """创建训练/验证/测试集分割 - 使用Time-FFM兼容的划分策略"""
        total_len = len(data)

        # 根据数据集类型确定划分策略
        if dataset_config.name in ['ETTh1', 'ETTh2']:  # ETTh datasets (hourly)
            # Time-FFM ETTh 固定划分：12/4/8个月
            border1s = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
            border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        elif dataset_config.name in ['ETTm1', 'ETTm2']:  # ETTm datasets (minute)
            # Time-FFM ETTm 固定划分：12/4/8个月 × 4 (15分钟间隔)
            border1s = [0, 12 * 30 * 24 * 4 - seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - seq_len]
            border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        else:
            # 对于其他数据集（Traffic, Weather, Electricity, Exchange），使用Time-FFM的70%/20%/10%划分
            train_end = int(total_len * 0.7)
            val_end = int(total_len * 0.9)
            border1s = [0, train_end - seq_len, val_end - seq_len]
            border2s = [train_end, val_end, total_len]

        # 确保边界不超过数据长度且合理
        border1s = [max(0, min(b, total_len - seq_len - 1)) for b in border1s]
        border2s = [min(b, total_len) for b in border2s]

        # 确保每个分割至少有seq_len个样本
        for i in range(len(border1s)):
            if border2s[i] - border1s[i] < seq_len:
                if i == 0:  # train set
                    border2s[i] = border1s[i] + seq_len
                else:
                    border1s[i] = border2s[i] - seq_len

        # 提取数据
        train_data = data[border1s[0]:border2s[0]]
        val_data = data[border1s[1]:border2s[1]]
        test_data = data[border1s[2]:border2s[2]]

        return train_data, val_data, test_data
    
    def create_dataloaders(self, dataset_name: str) -> Dict[str, DataLoader]:
        """为指定数据集创建数据加载器"""
        dataset_config = self.config.get_dataset_config(dataset_name)

        # 加载原始数据
        data, _ = self.load_single_dataset(dataset_config)

        # 创建StandardScaler并在所有数据上fit
        scaler = StandardScaler()
        scaler.fit(data)  # 在所有数据上fit

        # 对所有数据进行标准化
        data_scaled = scaler.transform(data)

        # 分割标准化后的数据 - 使用Time-FFM兼容的划分
        train_data_scaled, val_data_scaled, test_data_scaled = self.create_train_val_test_split(
            data_scaled, dataset_config, dataset_config.seq_len)

        # 保存scaler
        self.scalers[dataset_name] = scaler

        # 创建数据集（使用标准化后的数据）
        train_dataset = TimeSeriesDataset(train_data_scaled, dataset_config.seq_len, dataset_config.pred_len)
        val_dataset = TimeSeriesDataset(val_data_scaled, dataset_config.seq_len, dataset_config.pred_len)
        test_dataset = TimeSeriesDataset(test_data_scaled, dataset_config.seq_len, dataset_config.pred_len)

        # 创建数据加载器
        # ✅ 优化：添加pin_memory和persistent_workers加速数据加载
        pin_memory = getattr(self.config, 'pin_memory', True)
        persistent_workers = self.config.num_workers > 0

        dataloaders = {
            'train': DataLoader(
                train_dataset,
                batch_size=self.config.batch_size,
                shuffle=True,
                num_workers=self.config.num_workers,
                drop_last=True,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            ),
            'val': DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=self.config.num_workers,
                drop_last=False,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            ),
            'test': DataLoader(
                test_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                num_workers=self.config.num_workers,
                drop_last=False,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers
            )
        }

        # 保存数据集信息
        self.datasets_info[dataset_name] = {
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'test_size': len(test_dataset),
            'feature_dim': data.shape[1],
            'total_samples': len(data)
        }

        print(f"Created dataloaders for {dataset_name}:")
        print(f"  Train: {len(train_dataset)} samples (normalized)")
        print(f"  Val: {len(val_dataset)} samples (normalized)")
        print(f"  Test: {len(test_dataset)} samples (normalized)")
        print(f"  Features: {data.shape[1]}")
        print(f"  Data mean: {scaler.mean_.mean():.4f}, scale: {scaler.scale_.mean():.4f}")

        return dataloaders
    
    def create_all_dataloaders(self) -> Dict[str, Dict[str, DataLoader]]:
        """为所有数据集创建数据加载器"""
        all_dataloaders = {}
        
        for dataset_name in self.config.get_all_dataset_names():
            try:
                dataloaders = self.create_dataloaders(dataset_name)
                all_dataloaders[dataset_name] = dataloaders
            except Exception as e:
                print(f"Error loading dataset {dataset_name}: {e}")
                continue
        
        return all_dataloaders
    
    def get_scaler(self, dataset_name: str) -> StandardScaler:
        """获取指定数据集的标准化器"""
        if dataset_name not in self.scalers:
            raise ValueError(f"Scaler for dataset {dataset_name} not found")
        return self.scalers[dataset_name]
    
    def get_dataset_info(self, dataset_name: str) -> Dict:
        """获取数据集信息"""
        if dataset_name not in self.datasets_info:
            raise ValueError(f"Info for dataset {dataset_name} not found")
        return self.datasets_info[dataset_name]
    
    def get_all_datasets_info(self) -> Dict[str, Dict]:
        """获取所有数据集信息"""
        return self.datasets_info
    
    def inverse_transform(self, data: np.ndarray, dataset_name: str) -> np.ndarray:
        """反标准化数据"""
        scaler = self.get_scaler(dataset_name)
        return scaler.inverse_transform(data)
    
    def validate_all_datasets(self) -> bool:
        """验证所有数据集是否可以正常加载"""
        success_count = 0
        total_count = len(self.config.get_all_dataset_names())
        
        for dataset_name in self.config.get_all_dataset_names():
            try:
                dataset_config = self.config.get_dataset_config(dataset_name)
                data, _ = self.load_single_dataset(dataset_config)
                print(f"✅ {dataset_name}: {data.shape}")
                success_count += 1
            except Exception as e:
                print(f"❌ {dataset_name}: {e}")
        
        print(f"\nValidation Summary: {success_count}/{total_count} datasets loaded successfully")
        return success_count == total_count


def create_multi_dataset_loaders(config: MultiDatasetFederatedConfig) -> MultiDatasetLoader:
    """创建多数据集加载器的工厂函数"""
    loader = MultiDatasetLoader(config)
    
    # 验证数据集
    if not loader.validate_all_datasets():
        print("Warning: Some datasets failed to load")
    
    return loader


if __name__ == "__main__":
    # 测试多数据集加载器
    from config.multi_dataset_config import get_multi_dataset_config
    
    config = get_multi_dataset_config()
    loader = create_multi_dataset_loaders(config)
    
    # 创建所有数据加载器
    all_dataloaders = loader.create_all_dataloaders()
    
    print(f"\nSuccessfully created dataloaders for {len(all_dataloaders)} datasets")
    
    # 显示数据集信息
    print("\nDataset Information:")
    for name, info in loader.get_all_datasets_info().items():
        print(f"{name}: {info}")
