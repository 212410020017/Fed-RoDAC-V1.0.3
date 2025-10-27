"""
历史数据FIFO缓冲区

核心功能：
1. Teacher从历史数据池学习长期稳定模式
2. Student从最新实时数据学习短期适应模式
3. 实现时间维度上的非对称协作

作者：Fed-TSAR Team
日期：2025-10-21
"""

import numpy as np
import torch
from collections import deque
from typing import Tuple, Dict, Optional, List


class HistoryBuffer:
    """
    历史数据FIFO缓冲区
    
    核心机制：
    - FIFO队列：新数据进，老数据出
    - 随机采样：Teacher从历史池随机采样训练
    - 统计信息：监控缓冲区状态
    
    使用场景：
    - Teacher训练：从历史池采样，学习长期稳定模式
    - Student训练：使用最新数据，学习短期适应模式
    
    参数：
        max_size: 缓冲区最大容量（默认1000）
        seq_len: 输入序列长度
        pred_len: 预测序列长度
        feature_dim: 特征维度（可选，自动推断）
    """
    
    def __init__(self, max_size: int = 1000, seq_len: int = 96, 
                 pred_len: int = 96, feature_dim: Optional[int] = None):
        """初始化历史缓冲区"""
        self.max_size = max_size
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feature_dim = feature_dim
        
        # ✅ 使用deque实现FIFO队列（自动淘汰最老数据）
        self.buffer = deque(maxlen=max_size)
        
        # 统计信息
        self.total_samples = 0  # 总共添加的样本数
        self.overflow_count = 0  # 溢出次数（淘汰老数据的次数）
        self.sample_count = 0  # 总共采样的次数
        
        print(f"📚 HistoryBuffer初始化:")
        print(f"  最大容量: {max_size}")
        print(f"  序列长度: seq_len={seq_len}, pred_len={pred_len}")
        if feature_dim:
            print(f"  特征维度: {feature_dim}")
    
    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        """
        添加新样本到缓冲区（FIFO机制）
        
        参数：
            x: 输入序列，shape=(seq_len, feature_dim)
            y: 目标序列，shape=(pred_len, feature_dim)
        """
        # 自动推断特征维度
        if self.feature_dim is None and len(x.shape) >= 2:
            self.feature_dim = x.shape[-1]
        
        # 检查维度
        assert x.shape[0] == self.seq_len, \
            f"输入序列长度不匹配: 期望{self.seq_len}, 实际{x.shape[0]}"
        assert y.shape[0] == self.pred_len, \
            f"目标序列长度不匹配: 期望{self.pred_len}, 实际{y.shape[0]}"
        
        # 记录是否会溢出
        will_overflow = len(self.buffer) >= self.max_size
        
        # ✅ 添加到deque（满了自动淘汰最老的）
        self.buffer.append({
            'x': x.copy(),  # 深拷贝避免引用问题
            'y': y.copy(),
            'timestamp': self.total_samples  # 记录时间戳
        })
        
        # 更新统计信息
        self.total_samples += 1
        if will_overflow:
            self.overflow_count += 1
    
    def add_batch(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> int:
        """
        批量添加样本（便捷方法）
        
        参数：
            batch_x: 输入批次，shape=(batch_size, seq_len, feature_dim)
            batch_y: 目标批次，shape=(batch_size, pred_len, feature_dim)
        
        返回：
            添加的样本数量
        """
        # 转换为numpy
        if isinstance(batch_x, torch.Tensor):
            batch_x = batch_x.cpu().detach().numpy()
        if isinstance(batch_y, torch.Tensor):
            batch_y = batch_y.cpu().detach().numpy()
        
        # 逐个添加
        batch_size = len(batch_x)
        for i in range(batch_size):
            self.add(batch_x[i], batch_y[i])
        
        return batch_size
    
    def sample(self, batch_size: int, return_tensor: bool = False, 
               device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
        """
        随机采样batch（用于Teacher训练）
        
        参数：
            batch_size: 采样批次大小
            return_tensor: 是否返回torch.Tensor（默认返回numpy）
            device: 如果返回tensor，指定设备
        
        返回：
            (batch_x, batch_y): 采样的输入和目标
        """
        current_size = len(self.buffer)
        
        # ⚠️ 处理样本不足的情况
        if current_size == 0:
            raise ValueError("历史缓冲区为空，无法采样！请先添加数据。")
        
        # 如果请求的batch_size大于当前样本数，调整为当前样本数
        actual_batch_size = min(batch_size, current_size)
        if actual_batch_size < batch_size:
            print(f"⚠️  历史池样本不足: 请求{batch_size}, 实际{actual_batch_size}")
        
        # ✅ 随机采样（无重复）
        indices = np.random.choice(current_size, size=actual_batch_size, replace=False)
        
        # 提取数据
        batch_x = np.array([self.buffer[idx]['x'] for idx in indices])
        batch_y = np.array([self.buffer[idx]['y'] for idx in indices])
        
        # 更新统计
        self.sample_count += 1
        
        # 转换为tensor（如果需要）
        if return_tensor:
            batch_x = torch.from_numpy(batch_x).float().to(device)
            batch_y = torch.from_numpy(batch_y).float().to(device)
        
        return batch_x, batch_y
    
    def get_all(self, return_tensor: bool = False, 
                device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray]:
        """
        获取所有数据
        
        参数：
            return_tensor: 是否返回torch.Tensor
            device: 如果返回tensor，指定设备
        
        返回：
            (all_x, all_y): 所有输入和目标
        """
        if len(self.buffer) == 0:
            return np.array([]), np.array([])
        
        all_x = np.array([item['x'] for item in self.buffer])
        all_y = np.array([item['y'] for item in self.buffer])
        
        if return_tensor:
            all_x = torch.from_numpy(all_x).float().to(device)
            all_y = torch.from_numpy(all_y).float().to(device)
        
        return all_x, all_y
    
    def get_statistics(self) -> Dict[str, any]:
        """
        获取缓冲区统计信息
        
        返回：
            统计信息字典
        """
        current_size = len(self.buffer)
        utilization = current_size / self.max_size if self.max_size > 0 else 0.0
        
        # 计算时间跨度（最老和最新样本的时间戳差）
        time_span = 0
        if current_size > 0:
            oldest_timestamp = self.buffer[0]['timestamp']
            newest_timestamp = self.buffer[-1]['timestamp']
            time_span = newest_timestamp - oldest_timestamp
        
        return {
            'current_size': current_size,
            'max_size': self.max_size,
            'total_samples': self.total_samples,
            'overflow_count': self.overflow_count,
            'sample_count': self.sample_count,
            'utilization': utilization,
            'time_span': time_span,
            'is_full': current_size >= self.max_size
        }
    
    def clear(self) -> None:
        """清空缓冲区"""
        self.buffer.clear()
        print(f"🗑️  历史缓冲区已清空")
    
    def __len__(self) -> int:
        """返回当前缓冲区大小"""
        return len(self.buffer)
    
    def __repr__(self) -> str:
        """字符串表示"""
        stats = self.get_statistics()
        return (f"HistoryBuffer(size={stats['current_size']}/{stats['max_size']}, "
                f"utilization={stats['utilization']*100:.1f}%, "
                f"overflow={stats['overflow_count']})")


def test_history_buffer():
    """测试HistoryBuffer功能"""
    print("\n" + "="*60)
    print("测试HistoryBuffer")
    print("="*60)
    
    # 创建缓冲区
    buffer = HistoryBuffer(max_size=10, seq_len=96, pred_len=96)
    
    # 测试1: 添加数据
    print("\n📝 测试1: 添加数据")
    for i in range(5):
        x = np.random.randn(96, 7)
        y = np.random.randn(96, 7)
        buffer.add(x, y)
    print(f"添加5个样本后: {buffer}")
    
    # 测试2: 采样
    print("\n📝 测试2: 随机采样")
    batch_x, batch_y = buffer.sample(batch_size=3)
    print(f"采样结果: batch_x.shape={batch_x.shape}, batch_y.shape={batch_y.shape}")
    
    # 测试3: FIFO机制
    print("\n📝 测试3: FIFO机制（添加超过max_size的数据）")
    for i in range(8):
        x = np.random.randn(96, 7)
        y = np.random.randn(96, 7)
        buffer.add(x, y)
    print(f"再添加8个样本后: {buffer}")
    stats = buffer.get_statistics()
    print(f"统计信息: {stats}")
    assert stats['current_size'] == 10, "FIFO机制失败！"
    assert stats['overflow_count'] == 3, "溢出计数错误！"
    print("✅ FIFO机制正确！")
    
    # 测试4: 批量添加
    print("\n📝 测试4: 批量添加")
    batch_x = torch.randn(4, 96, 7)
    batch_y = torch.randn(4, 96, 7)
    added = buffer.add_batch(batch_x, batch_y)
    print(f"批量添加{added}个样本后: {buffer}")
    
    # 测试5: 获取所有数据
    print("\n📝 测试5: 获取所有数据")
    all_x, all_y = buffer.get_all()
    print(f"所有数据: all_x.shape={all_x.shape}, all_y.shape={all_y.shape}")
    
    print("\n✅ 所有测试通过！")


if __name__ == "__main__":
    test_history_buffer()

