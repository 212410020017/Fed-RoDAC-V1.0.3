"""
Fed-TSAR 智能联邦客户端
实现智能Teacher-Student自适应残差学习

核心特性:
1. 全局知识模型参与联邦学习，学习跨数据集共同模式
2. 本地适应模型保持本地化，学习残差和本地特性
3. 智能训练调度，基于损失和梯度的自适应训练策略
4. 自适应融合预测，动态学习最优融合权重
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
from tqdm import tqdm

from models.fed_tsar import FedTSARModel
from utils.metrics import calculate_metrics
from federated.smart_training_methods import (
    train_global_step, train_local_step, train_fusion_step,
    adaptive_predict, get_model_parameters, set_model_parameters,
    calculate_adaptive_loss_weights, update_training_strategy,
    print_training_summary
)
from federated.history_buffer import HistoryBuffer


class DatasetAdaptiveConfig:
    """数据集特定的自适应配置"""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.config = self._get_dataset_config()

    def _get_dataset_config(self) -> Dict:
        """根据数据集特性返回优化的超参数"""
        configs = {
            'ETTh1': {
                'global_lr': 5e-5,      # 降低全局学习率
                'local_lr': 1e-4,       # 降低本地学习率
                'fusion_lr': 2e-5,      # 融合网络学习率
                'batch_size': 32,
                'warmup_epochs': 3,     # 增加预热轮数
                'scheduler_patience': 4,
                'fusion_alpha': 0.5,    # 平衡融合权重
                'training_ratio': 0.6,  # 增加全局训练比例
            },
            'ETTh2': {
                'global_lr': 5e-5,      # 保持较低学习率
                'local_lr': 8e-5,       # 微调本地学习率
                'fusion_lr': 2e-5,
                'batch_size': 32,
                'warmup_epochs': 3,
                'scheduler_patience': 3,
                'fusion_alpha': 0.4,    # ETTh2表现好，保持设置
                'training_ratio': 0.3,
            },
            'ETTm1': {
                'global_lr': 3e-5,      # 大幅降低学习率
                'local_lr': 5e-5,       # 大幅降低学习率
                'fusion_lr': 1e-5,
                'batch_size': 64,
                'warmup_epochs': 2,     # 增加预热
                'scheduler_patience': 6,
                'fusion_alpha': 0.6,    # 调整融合权重
                'training_ratio': 0.7,  # 增加全局训练
            },
            'ETTm2': {
                'global_lr': 4e-5,      # 降低学习率
                'local_lr': 8e-5,       # 降低学习率
                'fusion_lr': 2e-5,
                'batch_size': 32,
                'warmup_epochs': 3,     # 增加预热
                'scheduler_patience': 4,
                'fusion_alpha': 0.5,
                'training_ratio': 0.5,  # 平衡训练比例
            },
            'Traffic': {
                'global_lr': 2e-5,      # 大幅降低学习率（高维数据敏感）
                'local_lr': 4e-5,       # 降低学习率
                'fusion_lr': 1e-5,
                'batch_size': 16,       # 保持小批量
                'warmup_epochs': 4,     # 增加预热轮数
                'scheduler_patience': 3,
                'fusion_alpha': 0.3,    # 更依赖本地适应
                'training_ratio': 0.2,
            },
            'Weather': {
                'global_lr': 6e-5,      # 微调学习率
                'local_lr': 8e-5,       # 微调学习率
                'fusion_lr': 3e-5,
                'batch_size': 64,
                'warmup_epochs': 2,     # 增加预热
                'scheduler_patience': 7,
                'fusion_alpha': 0.7,    # 稳定数据，依赖全局
                'training_ratio': 0.8,  # 增加全局训练
            },
            'Electricity': {
                'global_lr': 3e-5,      # 降低学习率
                'local_lr': 6e-5,       # 降低学习率
                'fusion_lr': 2e-5,
                'batch_size': 24,
                'warmup_epochs': 3,     # 增加预热
                'scheduler_patience': 4,
                'fusion_alpha': 0.4,
                'training_ratio': 0.4,  # 增加全局训练
            },
            'Exchange': {
                'global_lr': 8e-5,      # 微调学习率（Exchange表现好）
                'local_lr': 1e-4,       # 微调学习率
                'fusion_lr': 4e-5,
                'batch_size': 32,
                'warmup_epochs': 2,     # 增加预热
                'scheduler_patience': 5,
                'fusion_alpha': 0.6,    # Exchange表现好，保持设置
                'training_ratio': 0.6,  # 增加全局训练
            }
        }

        return configs.get(self.dataset_name, configs['ETTh1'])  # 默认配置


class LearningRateScheduler:
    """智能学习率调度器"""

    def __init__(self, optimizer, config):
        self.optimizer = optimizer
        self.config = config
        self.warmup_epochs = config.get('warmup_epochs', 2)
        self.scheduler_patience = config.get('scheduler_patience', 5)

        # 预热调度器
        self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, total_iters=self.warmup_epochs
        )

        # 主调度器 - 更保守的学习率衰减
        self.main_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.7, patience=self.scheduler_patience,
            min_lr=1e-7, threshold=1e-4
        )

        self.current_epoch = 0
        self.in_warmup = True

    def step(self, loss=None):
        """调度学习率"""
        if self.in_warmup and self.current_epoch < self.warmup_epochs:
            self.warmup_scheduler.step()
        else:
            if self.in_warmup:
                self.in_warmup = False
                print(f"Warmup completed at epoch {self.current_epoch}")

            if loss is not None:
                self.main_scheduler.step(loss)

        self.current_epoch += 1

    def get_lr(self):
        """获取当前学习率"""
        return self.optimizer.param_groups[0]['lr']


class FedTSARClient:
    """Fed-TSAR智能联邦客户端"""

    def __init__(self, client_id: int, model_config: Dict, train_loader, val_loader, test_loader,
                 dataset_name: str = 'ETTh1', device: str = 'cuda:0',
                 use_history_buffer: bool = True, buffer_size: int = 1000):
        """
        初始化智能联邦客户端

        参数：
            client_id: 客户端ID
            model_config: 模型配置
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            test_loader: 测试数据加载器
            dataset_name: 数据集名称
            device: 设备
            use_history_buffer: 是否使用历史缓冲区（时间分离训练）
            buffer_size: 历史缓冲区大小
        """
        self.client_id = client_id
        self.device = device
        self.model_config = model_config
        self.dataset_name = dataset_name

        # 数据集自适应配置
        self.adaptive_config = DatasetAdaptiveConfig(dataset_name)
        self.dataset_config = self.adaptive_config.config

        # 数据加载器
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # 创建模型
        self.model = FedTSARModel(model_config, device).to(device)

        # 自适应优化器
        self.global_optimizer = optim.Adam(
            self.model.global_model.parameters(),
            lr=self.dataset_config['global_lr']
        )
        self.local_optimizer = optim.Adam(
            self.model.local_model.parameters(),
            lr=self.dataset_config['local_lr']
        )
        self.fusion_optimizer = optim.Adam(
            self.model.adaptive_fusion.parameters(),
            lr=self.dataset_config.get('fusion_lr', self.dataset_config['local_lr'] * 0.5)
        )

        # 智能学习率调度器
        self.global_scheduler = LearningRateScheduler(self.global_optimizer, self.dataset_config)
        self.local_scheduler = LearningRateScheduler(self.local_optimizer, self.dataset_config)
        self.fusion_scheduler = LearningRateScheduler(self.fusion_optimizer, self.dataset_config)

        # 损失函数
        self.criterion = nn.MSELoss()

        # 训练配置
        self.residual_learning = True

        # ✅ 新增：历史缓冲区（Teacher-Student时间分离训练）
        self.use_history_buffer = use_history_buffer
        self.history_buffer = None

        if self.use_history_buffer:
            print(f"\n{'='*60}")
            print(f"Client {self.client_id}: 初始化历史缓冲区（时间分离训练）")
            print(f"{'='*60}")

            # 创建历史缓冲区
            self.history_buffer = HistoryBuffer(
                max_size=buffer_size,
                seq_len=model_config.get('seq_len', 96),
                pred_len=model_config.get('pred_len', 96)
            )

            # 用训练集前70%初始化历史池
            self._init_history_buffer()

    def _init_history_buffer(self):
        """用历史数据初始化缓冲区（填充70%）"""
        if self.history_buffer is None:
            return

        print(f"\n📚 正在初始化历史缓冲区...")

        init_samples = 0
        target_samples = int(self.history_buffer.max_size * 0.7)  # 填充70%

        # 从训练集采样初始化
        for batch_x, batch_y in self.train_loader:
            # 批量添加
            added = self.history_buffer.add_batch(batch_x, batch_y)
            init_samples += added

            if init_samples >= target_samples:
                break

        # 打印统计信息
        stats = self.history_buffer.get_statistics()
        print(f"✅ 缓冲区初始化完成:")
        print(f"  当前大小: {stats['current_size']}/{stats['max_size']}")
        print(f"  利用率: {stats['utilization']*100:.1f}%")
        print(f"  时间跨度: {stats['time_span']} 样本")
        print(f"{'='*60}\n")
        
    def smart_local_train(self, global_params: Optional[Dict] = None,
                         num_epochs: int = 2) -> Tuple[float, Dict[str, torch.Tensor]]:
        """
        智能本地训练 - 优化版（批量训练 + 纯残差学习）

        改进：
        1. 批量训练策略：先训练Teacher，再训练Student，最后训练Fusion
        2. ✅ 纯残差学习：Student学习完整的残差修正（已移除知识蒸馏）
        3. 减少模型切换开销
        """
        # 1. 更新全局模型参数（如果提供）
        if global_params is not None:
            self.model.set_global_parameters(global_params)

        # 2. 设置训练模式
        self.model.train()
        self.model.enable_residual_learning(self.residual_learning)

        # 训练历史记录
        total_losses = []
        global_losses = []
        local_losses = []
        fusion_losses = []

        # 梯度范数历史
        global_grad_norms = []
        local_grad_norms = []

        for epoch in range(num_epochs):
            epoch_losses = []
            epoch_global_losses = []
            epoch_local_losses = []
            epoch_fusion_losses = []

            # ✅ 优化：批量训练策略 - 减少模型切换
            # 阶段1：训练Teacher模型（全局知识学习）
            self.model.set_training_phase('global_only')
            pbar = tqdm(self.train_loader,
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Teacher]",
                       leave=False)

            for batch_idx, (batch_x, batch_y) in enumerate(pbar):
                # ✅ 优化：使用non_blocking加速GPU数据传输
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 训练Teacher
                loss_dict, grad_norm, _ = train_global_step(self, batch_x, batch_y)
                epoch_global_losses.append(loss_dict['global_loss'])
                global_grad_norms.append(grad_norm)

                pbar.set_postfix({'T_Loss': f"{loss_dict['global_loss']:.4f}"})

            pbar.close()

            # 阶段2：训练Student模型（纯残差学习）
            self.model.set_training_phase('local_only')
            pbar = tqdm(self.train_loader,
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Student]",
                       leave=False)

            for batch_idx, (batch_x, batch_y) in enumerate(pbar):
                # ✅ 优化：使用non_blocking加速GPU数据传输
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 训练Student（纯残差学习）
                loss_dict, grad_norm, _ = train_local_step(
                    self, batch_x, batch_y
                )
                epoch_local_losses.append(loss_dict['local_loss'])
                local_grad_norms.append(grad_norm)

                pbar.set_postfix({'S_Loss': f"{loss_dict['local_loss']:.4f}"})

            pbar.close()

            # 阶段3：训练Fusion网络（自适应融合）
            pbar = tqdm(self.train_loader,
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Fusion]",
                       leave=False)

            for batch_idx, (batch_x, batch_y) in enumerate(pbar):
                # ✅ 优化：使用non_blocking加速GPU数据传输
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 训练Fusion
                fusion_loss_dict = train_fusion_step(self, batch_x, batch_y)
                epoch_fusion_losses.append(fusion_loss_dict['fusion_loss'])

                pbar.set_postfix({
                    'F_Loss': f"{fusion_loss_dict['fusion_loss']:.4f}",
                    'λ': f"{fusion_loss_dict.get('lambda', 0):.3f}"
                })

            pbar.close()

            # 改进4: 学习率调度
            avg_global_loss = np.mean(epoch_global_losses) if epoch_global_losses else 0.0
            avg_local_loss = np.mean(epoch_local_losses) if epoch_local_losses else 0.0
            avg_fusion_loss = np.mean(epoch_fusion_losses) if epoch_fusion_losses else 0.0

            self.global_scheduler.step(avg_global_loss)
            self.local_scheduler.step(avg_local_loss)
            self.fusion_scheduler.step(avg_fusion_loss)

            # 记录epoch损失
            if epoch_global_losses:
                global_losses.extend(epoch_global_losses)
            if epoch_local_losses:
                local_losses.extend(epoch_local_losses)
            if epoch_fusion_losses:
                fusion_losses.extend(epoch_fusion_losses)

            # 打印训练摘要
            print(f"Client {self.client_id} Epoch {epoch + 1}/{num_epochs} Summary:")
            print(f"  Teacher Loss: {avg_global_loss:.6f} (LR: {self.global_scheduler.get_lr():.6f})")
            print(f"  Student Loss: {avg_local_loss:.6f} (LR: {self.local_scheduler.get_lr():.6f})")
            print(f"  Fusion Loss: {avg_fusion_loss:.6f} (LR: {self.fusion_scheduler.get_lr():.6f})")
            print(f"  λ: {self.model.adaptive_fusion.get_lambda():.4f}")

        # 计算平均损失
        avg_global_loss = np.mean(global_losses) if global_losses else 0.0
        avg_local_loss = np.mean(local_losses) if local_losses else 0.0
        avg_fusion_loss = np.mean(fusion_losses) if fusion_losses else 0.0

        print(f"Client {self.client_id} Smart Training Complete:")
        print(f"  Teacher Loss: {avg_global_loss:.6f}")
        print(f"  Student Loss: {avg_local_loss:.6f}")
        print(f"  Fusion Loss: {avg_fusion_loss:.6f}")

        # 返回全局模型参数用于联邦聚合
        updated_global_params = get_model_parameters(self)

        return avg_fusion_loss, updated_global_params

    def smart_local_train_with_buffer(self, global_params: Optional[Dict] = None,
                                     num_epochs: int = 2) -> Tuple[float, Dict[str, torch.Tensor]]:
        """
        改进的训练方法：Teacher从历史池采样，Student从最新数据学习

        核心改进：
        1. Teacher从history_buffer随机采样训练（学习长期稳定模式）
        2. Student从train_loader按时间顺序训练（学习短期适应模式）
        3. 训练后将新数据加入history_buffer（FIFO更新）
        4. ✅ 纯残差学习：Student学习完整的残差修正（已移除知识蒸馏）

        参数：
            global_params: 全局模型参数
            num_epochs: 训练轮数

        返回：
            (avg_loss, updated_global_params): 平均损失和更新后的全局参数
        """
        # 检查是否启用历史缓冲区
        if not self.use_history_buffer or self.history_buffer is None:
            print(f"⚠️  历史缓冲区未启用，回退到标准训练方法")
            return self.smart_local_train(global_params, num_epochs)

        # 1. 更新全局模型参数（如果提供）
        if global_params is not None:
            self.model.set_global_parameters(global_params)

        # 2. 设置训练模式
        self.model.train()
        self.model.enable_residual_learning(self.residual_learning)

        # 记录损失
        global_losses = []
        local_losses = []
        fusion_losses = []

        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} (时间分离训练)")
            print(f"{'='*60}")

            epoch_global_losses = []
            epoch_local_losses = []
            epoch_fusion_losses = []

            # ========== 阶段1: 训练Teacher（从历史池采样）==========
            print(f"📚 阶段1: Teacher训练（历史池采样 - 学习长期模式）")
            self.model.set_training_phase('global_only')

            num_teacher_batches = len(self.train_loader)
            batch_size = self.model_config.get('batch_size', 32)

            pbar = tqdm(range(num_teacher_batches),
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Teacher-History]",
                       leave=False)

            for batch_idx in pbar:
                try:
                    # ✅ 关键改动：从历史池采样而不是train_loader
                    hist_x, hist_y = self.history_buffer.sample(
                        batch_size=batch_size,
                        return_tensor=True,
                        device=self.device
                    )

                    # 训练Teacher
                    loss_dict, grad_norm, _ = train_global_step(self, hist_x, hist_y)
                    epoch_global_losses.append(loss_dict['global_loss'])

                    pbar.set_postfix({'T_Loss': f"{loss_dict['global_loss']:.4f}"})

                except ValueError as e:
                    # 历史池样本不足，跳过
                    print(f"⚠️  {e}")
                    break

            pbar.close()

            avg_teacher_loss = np.mean(epoch_global_losses) if epoch_global_losses else 0.0
            print(f"  Teacher Loss: {avg_teacher_loss:.6f} (从历史池采样)")

            # ========== 阶段2: 训练Student（最新实时数据）==========
            print(f"🔥 阶段2: Student训练（最新数据流 - 学习短期适应）")
            self.model.set_training_phase('local_only')

            new_samples_added = 0

            pbar = tqdm(self.train_loader,
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Student-Realtime]",
                       leave=False)

            for batch_x, batch_y in pbar:
                # ✅ 优化：使用non_blocking加速GPU数据传输
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 训练Student（使用最新数据，纯残差学习）
                loss_dict, grad_norm, _ = train_local_step(
                    self, batch_x, batch_y
                )
                epoch_local_losses.append(loss_dict['local_loss'])

                pbar.set_postfix({'S_Loss': f"{loss_dict['local_loss']:.4f}"})

                # ✅ 关键改动：训练后将新数据加入历史池（FIFO更新）
                added = self.history_buffer.add_batch(batch_x, batch_y)
                new_samples_added += added

            pbar.close()

            avg_student_loss = np.mean(epoch_local_losses) if epoch_local_losses else 0.0
            print(f"  Student Loss: {avg_student_loss:.6f} (最新数据)")
            print(f"  ✅ 新数据加入历史池: {new_samples_added} 样本")

            # 打印缓冲区状态
            stats = self.history_buffer.get_statistics()
            print(f"  📊 历史池状态: {stats['current_size']}/{stats['max_size']}, "
                  f"利用率: {stats['utilization']*100:.1f}%, "
                  f"溢出次数: {stats['overflow_count']}")

            # ========== 阶段3: 训练Fusion（自适应融合）==========
            print(f"⚡ 阶段3: Fusion训练（自适应融合）")

            pbar = tqdm(self.train_loader,
                       desc=f"Client {self.client_id} Epoch {epoch+1}/{num_epochs} [Fusion]",
                       leave=False)

            for batch_x, batch_y in pbar:
                batch_x = batch_x.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)

                # 训练Fusion
                fusion_loss_dict = train_fusion_step(self, batch_x, batch_y)
                epoch_fusion_losses.append(fusion_loss_dict['fusion_loss'])

                pbar.set_postfix({'F_Loss': f"{fusion_loss_dict['fusion_loss']:.4f}"})

            pbar.close()

            avg_fusion_loss = np.mean(epoch_fusion_losses) if epoch_fusion_losses else 0.0
            print(f"  Fusion Loss: {avg_fusion_loss:.6f}")

            # 学习率调度
            self.global_scheduler.step(avg_teacher_loss)
            self.local_scheduler.step(avg_student_loss)
            self.fusion_scheduler.step(avg_fusion_loss)

            # 记录epoch损失
            if epoch_global_losses:
                global_losses.extend(epoch_global_losses)
            if epoch_local_losses:
                local_losses.extend(epoch_local_losses)
            if epoch_fusion_losses:
                fusion_losses.extend(epoch_fusion_losses)

            # 打印训练摘要
            print(f"Client {self.client_id} Epoch {epoch + 1}/{num_epochs} Summary:")
            print(f"  Teacher Loss: {avg_teacher_loss:.6f} (LR: {self.global_scheduler.get_lr():.6f})")
            print(f"  Student Loss: {avg_student_loss:.6f} (LR: {self.local_scheduler.get_lr():.6f})")
            print(f"  Fusion Loss: {avg_fusion_loss:.6f} (LR: {self.fusion_scheduler.get_lr():.6f})")
            print(f"  λ: {self.model.adaptive_fusion.get_lambda():.4f}")

        # 计算平均损失
        avg_global_loss = np.mean(global_losses) if global_losses else 0.0
        avg_local_loss = np.mean(local_losses) if local_losses else 0.0
        avg_fusion_loss = np.mean(fusion_losses) if fusion_losses else 0.0

        print(f"\nClient {self.client_id} 时间分离训练完成:")
        print(f"  Teacher Loss: {avg_global_loss:.6f} (历史池)")
        print(f"  Student Loss: {avg_local_loss:.6f} (最新数据)")
        print(f"  Fusion Loss: {avg_fusion_loss:.6f}")

        # 返回全局模型参数用于联邦聚合
        updated_global_params = get_model_parameters(self)

        return avg_fusion_loss, updated_global_params

    # 保持向后兼容的方法
    def local_train(self, global_teacher_params: Optional[Dict] = None,
                   num_epochs: int = 2) -> Tuple[float, Dict[str, torch.Tensor]]:
        """
        向后兼容的训练方法（自动选择训练策略）

        如果启用历史缓冲区，使用时间分离训练；否则使用标准训练
        """
        if self.use_history_buffer and self.history_buffer is not None:
            return self.smart_local_train_with_buffer(global_teacher_params, num_epochs)
        else:
            return self.smart_local_train(global_teacher_params, num_epochs)
    
    # 旧方法保留用于向后兼容
    def _train_teacher_step(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> Dict[str, float]:
        """Teacher模型训练步骤（向后兼容）"""
        return train_global_step(self, batch_x, batch_y)[0]
    
    def _train_student_step(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> Dict[str, float]:
        """Student模型训练步骤（向后兼容）"""
        return train_local_step(self, batch_x, batch_y)[0]
    
    def smart_local_test(self, global_params: Optional[Dict] = None) -> Dict[str, float]:
        """智能本地测试，返回教师、协作(Teacher+Student)与自适应融合三种评估"""
        if global_params is not None:
            set_model_parameters(self, global_params)

        self.model.eval()
        teacher_preds = []
        collab_preds = []
        fusion_preds = []
        targets = []

        print(f"Client {self.client_id} Testing (teacher / collaborative / fusion)...")

        with torch.no_grad():
            for batch_x, batch_y in tqdm(self.test_loader, desc="Testing", leave=False):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                # Teacher 预测
                global_outputs = self.model.global_model(batch_x)
                if isinstance(global_outputs, dict):
                    global_pred = global_outputs['pred']
                else:
                    global_pred = global_outputs

                # Student 局部预测（残差/本地）
                local_outputs = self.model.local_model(batch_x, train=False)
                if isinstance(local_outputs, dict):
                    local_pred = local_outputs['pred']
                else:
                    local_pred = local_outputs

                # ✅ 计算Student的完整预测
                if self.residual_learning:
                    student_full_pred = global_pred + local_pred  # Student完整预测
                    collab_pred = student_full_pred  # Collaborative就是Student的完整预测
                else:
                    student_full_pred = local_pred
                    collab_pred = local_pred

                # ✅ 修复后：Fusion融合两个完整预测
                # Fusion接收Teacher和Student的完整预测，而不是Teacher预测+残差
                fused_pred, _ = self.model.adaptive_fusion(
                    global_pred,        # Teacher完整预测
                    student_full_pred,  # Student完整预测（不是残差！）
                    context=batch_x
                )

                teacher_preds.append(global_pred.cpu().numpy())
                collab_preds.append(collab_pred.cpu().numpy())
                fusion_preds.append(fused_pred.cpu().numpy())
                targets.append(batch_y.cpu().numpy())

        # 合并
        teacher_preds = np.concatenate(teacher_preds, axis=0)
        collab_preds = np.concatenate(collab_preds, axis=0)
        fusion_preds = np.concatenate(fusion_preds, axis=0)
        targets = np.concatenate(targets, axis=0)

        # 计算指标
        def eval_metrics(pred, tgt):
            mse = np.mean((pred - tgt) ** 2)
            mae = np.mean(np.abs(pred - tgt))
            rmse = np.sqrt(mse)
            return {'mse': mse, 'mae': mae, 'rmse': rmse}

        teacher_metrics = eval_metrics(teacher_preds, targets)
        collab_metrics = eval_metrics(collab_preds, targets)
        fusion_metrics = eval_metrics(fusion_preds, targets)

        metrics = {
            'teacher': teacher_metrics,
            'collab': collab_metrics,
            'fusion': fusion_metrics,
            'test_samples': len(targets)
        }

        print(f"Client {self.client_id} Test Results:")
        print(f"  Teacher     - MSE: {teacher_metrics['mse']:.6f}, MAE: {teacher_metrics['mae']:.6f}")
        print(f"  Collaborative- MSE: {collab_metrics['mse']:.6f}, MAE: {collab_metrics['mae']:.6f}")
        print(f"  Fusion      - MSE: {fusion_metrics['mse']:.6f}, MAE: {fusion_metrics['mae']:.6f}")
        print(f"  Test Samples: {len(targets)}")

        return metrics

    def local_test(self, global_teacher_params: Optional[Dict] = None) -> Dict[str, float]:
        """向后兼容的测试方法（返回多分支指标）"""
        return self.smart_local_test(global_teacher_params)

    def diagnose_model_performance(self, val_loader=None) -> None:
        """
        诊断模型各组件性能，验证修复是否成功

        期望结果：
        1. Collaborative Loss ≤ Teacher Loss（Student有效修正）
        2. Fusion Loss ≤ Collaborative Loss（Fusion有效融合）

        Args:
            val_loader: 验证数据加载器，如果为None则使用self.val_loader
        """
        if val_loader is None:
            val_loader = self.val_loader

        if val_loader is None:
            print(f"⚠️  Client {self.client_id}: No validation loader available for diagnosis")
            return

        self.model.eval()

        teacher_losses = []
        collab_losses = []
        fusion_losses = []

        print(f"\n{'='*70}")
        print(f"🔍 Client {self.client_id} 模型性能诊断")
        print(f"{'='*70}")

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                # 获取各种预测
                teacher_outputs = self.model.global_model(batch_x)
                student_outputs = self.model.local_model(batch_x, train=False)

                if isinstance(teacher_outputs, dict):
                    teacher_pred = teacher_outputs['pred']
                else:
                    teacher_pred = teacher_outputs

                if isinstance(student_outputs, dict):
                    student_residual = student_outputs['pred']
                else:
                    student_residual = student_outputs

                # 计算完整预测
                if self.residual_learning:
                    student_full_pred = teacher_pred + student_residual
                else:
                    student_full_pred = student_residual

                # Fusion预测
                fused_pred, fusion_info = self.model.adaptive_fusion(
                    teacher_pred, student_full_pred, context=batch_x
                )

                # 计算损失
                teacher_loss = F.mse_loss(teacher_pred, batch_y)
                collab_loss = F.mse_loss(student_full_pred, batch_y)
                fusion_loss = F.mse_loss(fused_pred, batch_y)

                teacher_losses.append(teacher_loss.item())
                collab_losses.append(collab_loss.item())
                fusion_losses.append(fusion_loss.item())

        # 统计结果
        avg_teacher = np.mean(teacher_losses)
        avg_collab = np.mean(collab_losses)
        avg_fusion = np.mean(fusion_losses)

        print(f"\n📊 验证集平均损失:")
        print(f"  Teacher Only:      {avg_teacher:.6f}")
        print(f"  Collaborative:     {avg_collab:.6f}")
        print(f"  Fusion:            {avg_fusion:.6f}")

        # ✅ 关键验证
        print(f"\n✅ 性能验证:")
        if avg_collab <= avg_teacher:
            improvement = (avg_teacher - avg_collab) / avg_teacher * 100
            print(f"  ✓ Collaborative ≤ Teacher: 通过 (改进: {improvement:.2f}%)")
        else:
            degradation = (avg_collab - avg_teacher) / avg_teacher * 100
            print(f"  ✗ Collaborative > Teacher: 失败 (退化: {degradation:.2f}%)")
            print(f"    → 检查Student的残差学习是否正确")

        if avg_fusion <= avg_collab:
            improvement = (avg_collab - avg_fusion) / avg_collab * 100
            print(f"  ✓ Fusion ≤ Collaborative: 通过 (改进: {improvement:.2f}%)")
        else:
            degradation = (avg_fusion - avg_collab) / avg_collab * 100
            print(f"  ✗ Fusion > Collaborative: 失败 (退化: {degradation:.2f}%)")
            print(f"    → 检查Fusion的输入是否为完整预测")

        if avg_fusion <= avg_teacher:
            improvement = (avg_teacher - avg_fusion) / avg_teacher * 100
            print(f"  ✓ Fusion ≤ Teacher: 通过 (改进: {improvement:.2f}%)")
            print(f"\n🎉 修复成功！协同学习框架正常工作！")
        else:
            degradation = (avg_fusion - avg_teacher) / avg_teacher * 100
            print(f"  ✗ Fusion > Teacher: 失败 (退化: {degradation:.2f}%)")
            print(f"\n⚠️  修复未完全生效，需要进一步检查")

        print(f"{'='*70}\n")

    def _student_predict(self, batch_x: torch.Tensor) -> torch.Tensor:
        """使用Student模型进行预测"""
        if self.residual_learning:
            # 残差预测模式：Teacher基础预测 + Student残差
            teacher_outputs = self.model.teacher_model(batch_x)
            if isinstance(teacher_outputs, dict):
                teacher_pred = teacher_outputs['pred']
            else:
                teacher_pred = teacher_outputs
                
            student_outputs = self.model.student_model(batch_x, train=False)
            if isinstance(student_outputs, dict):
                student_residual = student_outputs['pred']
            else:
                student_residual = student_outputs
            final_pred = teacher_pred + student_residual
        else:
            # 独立预测模式：Student直接预测
            student_outputs = self.model.student_model(batch_x, train=False)
            if isinstance(student_outputs, dict):
                final_pred = student_outputs['pred']
            else:
                final_pred = student_outputs
        
        return final_pred
    
    def get_data_size(self) -> int:
        """获取训练数据大小"""
        return len(self.train_loader.dataset)
    
    def get_model_info(self) -> Dict[str, any]:
        """获取模型信息"""
        info = self.model.get_model_info()
        info.update({
            'client_id': self.client_id,
            'data_size': self.get_data_size(),
            'residual_learning': self.residual_learning,
            'device': self.device
        })
        return info
    
    def set_residual_learning(self, enable: bool) -> None:
        """设置残差学习模式"""
        self.residual_learning = enable
        self.model.enable_residual_learning(enable)

    def save_client_model(self, filepath: str, additional_info: Dict = None) -> None:
        """
        保存客户端模型（包括全局模型和本地模型）

        Args:
            filepath: 保存路径
            additional_info: 额外信息（如训练指标等）
        """
        import os

        # 确保目录存在
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # 准备保存的内容
        save_dict = {
            'client_id': self.client_id,
            'dataset_name': self.dataset_name,
            'model_config': self.model_config,
            'global_model_state_dict': self.model.global_model.state_dict(),
            'local_model_state_dict': self.model.local_model.state_dict(),
            'fusion_network_state_dict': self.model.adaptive_fusion.state_dict(),
            'global_optimizer_state_dict': self.global_optimizer.state_dict(),
            'local_optimizer_state_dict': self.local_optimizer.state_dict(),
            'fusion_optimizer_state_dict': self.fusion_optimizer.state_dict(),
            'residual_learning': self.residual_learning,
            'dataset_config': self.dataset_config,
        }

        # 添加额外信息
        if additional_info:
            save_dict['additional_info'] = additional_info

        # 保存模型
        torch.save(save_dict, filepath)
        print(f"✅ Client {self.client_id} ({self.dataset_name}) model saved to {filepath}")

    def load_client_model(self, filepath: str) -> Dict:
        """
        加载客户端模型

        Args:
            filepath: 模型路径

        Returns:
            额外信息字典
        """
        # Note: weights_only=False is needed for compatibility with saved models
        # that contain custom objects (safe for trusted checkpoints)
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        # 加载模型状态
        self.model.global_model.load_state_dict(checkpoint['global_model_state_dict'])
        self.model.local_model.load_state_dict(checkpoint['local_model_state_dict'])
        self.model.adaptive_fusion.load_state_dict(checkpoint['fusion_network_state_dict'])

        # 加载优化器状态
        self.global_optimizer.load_state_dict(checkpoint['global_optimizer_state_dict'])
        self.local_optimizer.load_state_dict(checkpoint['local_optimizer_state_dict'])
        self.fusion_optimizer.load_state_dict(checkpoint['fusion_optimizer_state_dict'])

        # 加载其他配置
        self.residual_learning = checkpoint.get('residual_learning', True)

        print(f"✅ Client {self.client_id} ({self.dataset_name}) model loaded from {filepath}")

        return checkpoint.get('additional_info', {})
