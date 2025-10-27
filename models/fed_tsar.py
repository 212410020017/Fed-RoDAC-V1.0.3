"""
Fed-TSAR模型实现
Federated Teacher-Student Adaptive Residual learning

核心特点：
1. 智能交替训练策略
2. 自适应权重融合机制
3. 数据集特定超参数优化
4. 学习率调度和预热机制
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np

from models.teacher_model import GlobalKnowledgeModel
from models.student_model import LocalAdaptiveModel


class AdaptiveFusionNetwork(nn.Module):
    """简化的残差式自适应融合网络

    核心思想：
    final_pred = teacher_pred + λ * student_pred

    - Teacher预测作为基准值（全局知识）
    - Student预测作为偏置修正（本地适应）
    - λ 是可学习的标量，不限制范围（可以是任意实数）
    - 网络学习最优的 λ 使融合结果最接近真实值

    优势：
    1. 简化设计，减少计算负担
    2. 更符合"修正"的物理意义
    3. 避免权重约束导致的收敛问题
    4. λ 可以是负数（反向修正）或大于1（放大修正）
    """

    def __init__(self, config, min_teacher_weight: float = None):
        super(AdaptiveFusionNetwork, self).__init__()

        self.config = config

        # λ初始化为0.5（让它自由学习最优值）
        # 融合公式: final = teacher + λ * student_residual
        self.lambda_param = nn.Parameter(torch.tensor(0.5))

        print(f"🔧 AdaptiveFusionNetwork初始化 (残差式融合)")
        print(f"   融合公式: final = teacher + λ * student_residual")
        print(f"   λ 初始值: {self.lambda_param.item():.4f}")
        print(f"   λ 范围: 无约束，自由学习")

    def set_min_teacher_weight(self, min_weight: float):
        """保留接口兼容性（新设计不需要此约束）"""
        pass  # 新设计不需要权重约束

    def forward(self, teacher_pred, student_pred, context=None):
        """
        简化的残差式融合

        Args:
            teacher_pred: Teacher模型预测 [batch, pred_len, features] - 基准值
            student_pred: Student模型预测 [batch, pred_len, features] - 修正值
            context: 上下文信息（保留接口兼容性，但不使用）

        Returns:
            fused_pred: 融合预测 [batch, pred_len, features]
            lambda_info: λ信息字典
        """
        # 残差式融合: final = teacher + λ * student
        fused_pred = teacher_pred + self.lambda_param * student_pred

        # 返回λ信息用于监控
        batch_size = teacher_pred.size(0)
        lambda_info = torch.ones(batch_size, 2, device=teacher_pred.device)
        lambda_info[:, 0] = 1.0  # Teacher权重固定为1（基准）
        lambda_info[:, 1] = self.lambda_param.item()  # Student权重为λ

        return fused_pred, lambda_info

    def get_lambda(self):
        """获取当前λ值"""
        return self.lambda_param.item()

    def get_lambda_regularization(self, target_lambda=1.0, weight=0.01):
        """
        获取λ的正则化损失

        鼓励λ接近目标值（默认1.0），因为：
        - λ=1时，final = teacher + residual，完全信任Student的残差
        - λ偏离1太多，说明Student学习的残差不准确

        Args:
            target_lambda: 目标λ值（默认1.0）
            weight: 正则化权重（默认0.01）

        Returns:
            正则化损失
        """
        return weight * (self.lambda_param - target_lambda) ** 2


class SmartTrainingScheduler:
    """智能训练调度器 - 基于损失和梯度的智能交替训练（性能优化版）"""

    def __init__(self, config):
        # ⚡ 性能优化：使用collections.deque代替list，O(1)的append和popleft操作
        from collections import deque
        self.global_loss_history = deque(maxlen=10)  # 自动维护最大长度
        self.local_loss_history = deque(maxlen=10)
        self.global_grad_norm_history = deque(maxlen=10)
        self.local_grad_norm_history = deque(maxlen=10)

        # 调度参数
        self.loss_threshold = 0.1  # 损失差异阈值
        self.grad_threshold = 0.1  # 梯度范数阈值
        self.window_size = 10      # 历史窗口大小

        # 当前训练偏好
        self.current_preference = 'balanced'  # 'global', 'local', 'balanced'

    def should_train_global(self, batch_idx, global_loss=None, local_loss=None,
                           global_grad_norm=None, local_grad_norm=None):
        """
        智能决策是否训练全局模型

        Args:
            batch_idx: 当前批次索引
            global_loss: 全局模型损失
            local_loss: 本地模型损失
            global_grad_norm: 全局模型梯度范数
            local_grad_norm: 本地模型梯度范数
        """
        # ⚡ 性能优化：使用deque的append，自动维护最大长度，无需手动pop
        if global_loss is not None:
            self.global_loss_history.append(global_loss)

        if local_loss is not None:
            self.local_loss_history.append(local_loss)

        if global_grad_norm is not None:
            self.global_grad_norm_history.append(global_grad_norm)

        if local_grad_norm is not None:
            self.local_grad_norm_history.append(local_grad_norm)

        # 智能决策逻辑
        if len(self.global_loss_history) >= 5 and len(self.local_loss_history) >= 5:
            # ⚡ 性能优化：直接使用numpy数组计算，避免列表切片
            avg_global_loss = np.mean(list(self.global_loss_history)[-5:])
            avg_local_loss = np.mean(list(self.local_loss_history)[-5:])

            # 如果全局模型损失明显更高，优先训练全局模型
            if avg_global_loss > avg_local_loss + self.loss_threshold:
                return True
            # 如果本地模型损失明显更高，优先训练本地模型
            elif avg_local_loss > avg_global_loss + self.loss_threshold:
                return False

        # 基于梯度范数的决策
        if len(self.global_grad_norm_history) >= 3 and len(self.local_grad_norm_history) >= 3:
            avg_global_grad = np.mean(list(self.global_grad_norm_history)[-3:])
            avg_local_grad = np.mean(list(self.local_grad_norm_history)[-3:])

            # 梯度范数大的模型需要更多训练
            if avg_global_grad > avg_local_grad + self.grad_threshold:
                return True
            elif avg_local_grad > avg_global_grad + self.grad_threshold:
                return False

        # 默认交替训练
        return batch_idx % 2 == 0


class FedTSARModel(nn.Module):
    """
    Fed-TSAR模型 - 智能联邦Teacher-Student自适应残差学习

    核心创新:
    1. 全局知识模型: 联邦学习载体，学习跨数据集的共同模式
    2. 本地适应模型: 预测主体，通过智能残差学习适应本地特性
    3. 自适应融合: 动态学习最优融合权重
    4. 智能训练: 基于损失和梯度的智能交替训练策略
    """
    
    def __init__(self, config, device: str = 'cuda'):
        super(FedTSARModel, self).__init__()

        self.config = config
        self.device = device

        # 将字典配置转换为对象配置
        if isinstance(config, dict):
            self.config_obj = type('Config', (), config)()
        else:
            self.config_obj = config

        # 全局知识模型：联邦学习载体，学习跨数据集共同模式
        self.global_model = GlobalKnowledgeModel(self.config_obj)

        # 初始化自适应策略参数
        self.teacher_loss_weight, self.student_loss_weight, self.fusion_loss_weight = self._get_adaptive_loss_weights()

        # 本地适应模型：预测主体，学习本地特性
        self.local_model = LocalAdaptiveModel(self.config_obj)

        # 简化的残差式自适应融合网络（不需要权重约束）
        self.adaptive_fusion = AdaptiveFusionNetwork(self.config_obj)

        # 智能训练调度器
        self.training_scheduler = SmartTrainingScheduler(self.config_obj)

        # 训练模式标志
        self.training_phase = 'adaptive'  # 'global_only', 'local_only', 'adaptive'

        # 预测模式
        self.prediction_mode = 'adaptive_fusion'  # 'local_only', 'adaptive_fusion'

        # 残差学习参数
        self.residual_learning = True
        self.global_detach = True  # 全局模型梯度是否分离

        # 自适应损失权重
        self.adaptive_loss_weights = True
        self.base_global_weight = 0.3
        self.base_local_weight = 0.7

        print(f"🔧 Fed-TSAR初始化 - 预测长度: {self.config_obj.pred_len}")
        print(f"   损失权重: Teacher={self.teacher_loss_weight:.2f}, Student={self.student_loss_weight:.2f}, Fusion={self.fusion_loss_weight:.2f}")
        print(f"   融合方式: 残差式 (final = teacher + λ * student)")
        print(f"   λ 初始值: {self.adaptive_fusion.get_lambda():.4f}")

        # Move model to device
        self.to(device)
        print(f"   Model moved to device: {device}")

    def _get_adaptive_loss_weights(self):
        """
        根据预测长度获取自适应损失权重

        ✅ 修复：使用平衡的损失权重
        - Teacher损失：确保基准预测质量（提高权重）
        - Student损失：确保修正值的有效性（保持权重）
        - Fusion损失：确保最终预测质量（降低权重，避免过拟合）
        """
        pred_len = self.config_obj.pred_len

        if pred_len <= 96:
            # 短期预测：平衡Teacher和Fusion
            return 0.4, 0.2, 0.4
        elif pred_len <= 192:
            # 中期预测：平衡Teacher和Fusion
            return 0.4, 0.2, 0.4
        elif pred_len <= 336:
            # 长期预测：略微增强Teacher
            return 0.45, 0.15, 0.4
        else:
            # 超长期预测：最大化Teacher权重
            return 0.5, 0.1, 0.4
        
    def forward(self, x: torch.Tensor, mode: str = 'inference') -> Dict[str, torch.Tensor]:
        """
        智能前向传播

        Args:
            x: 输入张量 [batch_size, seq_len, features]
            mode: 模式 'training', 'inference', 'global_only', 'local_only'

        Returns:
            包含预测结果的字典
        """
        outputs = {}

        if mode in ['training', 'global_only', 'inference']:
            # 全局知识模型前向传播
            global_pred = self.global_model(x)
            outputs['global_pred'] = global_pred

        if mode in ['training', 'local_only', 'inference']:
            if self.residual_learning and mode == 'training':
                # 残差学习模式：本地模型学习残差
                local_pred = self.local_model(x, train=True)
                outputs['local_pred'] = local_pred
            else:
                # 独立预测模式：本地模型直接预测
                local_pred = self.local_model(x, train=(mode == 'training'))
                outputs['local_pred'] = local_pred

        # 根据预测模式确定最终输出
        if self.prediction_mode == 'adaptive_fusion':
            if 'global_pred' in outputs and 'local_pred' in outputs:
                # 修复：正确实现残差学习机制
                global_pred_tensor = outputs['global_pred']['pred'] if isinstance(outputs['global_pred'], dict) else outputs['global_pred']
                local_pred_tensor = outputs['local_pred']['pred'] if isinstance(outputs['local_pred'], dict) else outputs['local_pred']

                # 存储Teacher和Student预测用于损失计算
                outputs['teacher_pred'] = global_pred_tensor
                outputs['student_pred'] = local_pred_tensor

                if self.residual_learning:
                    # 残差式融合：final = teacher + λ * student
                    # Teacher预测作为基准，Student预测作为修正
                    fused_pred, lambda_info = self.adaptive_fusion(
                        global_pred_tensor, local_pred_tensor, context=x
                    )

                    outputs['residual_combined_pred'] = global_pred_tensor + local_pred_tensor
                else:
                    # 直接融合两个独立预测
                    fused_pred, lambda_info = self.adaptive_fusion(
                        global_pred_tensor, local_pred_tensor, context=x
                    )

                outputs['pred'] = fused_pred
                outputs['fusion_weights'] = lambda_info

                # 记录融合权重用于监控
                if mode == 'training':
                    self.record_fusion_weights(lambda_info)
            elif 'global_pred' in outputs:
                # 只有全局预测时的处理
                global_pred_tensor = outputs['global_pred']['pred'] if isinstance(outputs['global_pred'], dict) else outputs['global_pred']
                outputs['teacher_pred'] = global_pred_tensor
                outputs['pred'] = global_pred_tensor
            elif 'local_pred' in outputs:
                # 只有本地预测时的处理
                local_pred_tensor = outputs['local_pred']['pred'] if isinstance(outputs['local_pred'], dict) else outputs['local_pred']
                outputs['student_pred'] = local_pred_tensor
                outputs['pred'] = local_pred_tensor
            else:
                # 没有任何预测时的默认处理
                outputs['pred'] = torch.zeros(x.size(0), self.config_obj.pred_len, x.size(2), device=x.device)
        elif self.prediction_mode == 'teacher_only':
            # Teacher-only模式：只使用全局模型预测
            if 'global_pred' in outputs:
                global_pred_tensor = outputs['global_pred']['pred'] if isinstance(outputs['global_pred'], dict) else outputs['global_pred']
                outputs['teacher_pred'] = global_pred_tensor
                outputs['pred'] = global_pred_tensor
            else:
                # 如果没有全局预测，创建零张量
                outputs['pred'] = torch.zeros(x.size(0), self.config_obj.pred_len, x.size(2), device=x.device)
        elif self.prediction_mode == 'student_only':
            # Student-only模式：只使用本地模型预测
            if 'local_pred' in outputs:
                local_pred_tensor = outputs['local_pred']['pred'] if isinstance(outputs['local_pred'], dict) else outputs['local_pred']
                outputs['student_pred'] = local_pred_tensor
                outputs['pred'] = local_pred_tensor
            else:
                # 如果没有本地预测，创建零张量
                outputs['pred'] = torch.zeros(x.size(0), self.config_obj.pred_len, x.size(2), device=x.device)
        else:
            # 默认模式：优先使用融合预测，然后是Teacher，最后是Student
            if 'global_pred' in outputs:
                global_pred_tensor = outputs['global_pred']['pred'] if isinstance(outputs['global_pred'], dict) else outputs['global_pred']
                outputs['teacher_pred'] = global_pred_tensor
                outputs['pred'] = global_pred_tensor
            elif 'local_pred' in outputs:
                local_pred_tensor = outputs['local_pred']['pred'] if isinstance(outputs['local_pred'], dict) else outputs['local_pred']
                outputs['student_pred'] = local_pred_tensor
                outputs['pred'] = local_pred_tensor
            else:
                outputs['pred'] = torch.zeros(x.size(0), self.config_obj.pred_len, x.size(2), device=x.device)
        
        return outputs

    def set_global_parameters(self, params: Dict[str, torch.Tensor]):
        """设置全局模型参数"""
        self.global_model.load_state_dict(params)

    def get_global_parameters(self) -> Dict[str, torch.Tensor]:
        """获取全局模型参数"""
        return self.global_model.state_dict()

    def enable_residual_learning(self, enable: bool):
        """启用/禁用残差学习"""
        self.residual_learning = enable

    def update_adaptive_strategy(self, new_pred_len: int):
        """动态更新预测长度自适应策略"""
        # 更新损失权重
        self.teacher_loss_weight, self.student_loss_weight, self.fusion_loss_weight = self._get_adaptive_loss_weights_for_pred_len(new_pred_len)

        print(f"🔄 更新自适应策略 - 预测长度: {new_pred_len}")
        print(f"   新损失权重: Teacher={self.teacher_loss_weight:.2f}, Student={self.student_loss_weight:.2f}, Fusion={self.fusion_loss_weight:.2f}")
        print(f"   当前λ值: {self.adaptive_fusion.get_lambda():.4f}")

    def _get_adaptive_loss_weights_for_pred_len(self, pred_len: int):
        """
        为指定预测长度获取自适应损失权重

        ✅ 修复：平衡Teacher和Fusion权重，避免过度依赖不稳定的融合
        - 提高Teacher权重（确保基准稳定）
        - 降低Fusion权重（避免过拟合）
        - 保持Student权重（学习残差）
        """
        if pred_len <= 96:
            return 0.4, 0.2, 0.4  # Teacher, Student, Fusion
        elif pred_len <= 192:
            return 0.4, 0.2, 0.4
        elif pred_len <= 336:
            return 0.45, 0.15, 0.4
        else:
            return 0.5, 0.1, 0.4

    def get_fusion_weight_statistics(self) -> Dict:
        """获取融合权重统计信息（用于监控）"""
        if not hasattr(self, '_lambda_history'):
            return {'message': 'No lambda history available'}

        if len(self._lambda_history) == 0:
            return {'message': 'No lambda values recorded yet'}

        recent_lambdas = self._lambda_history[-100:]  # 最近100个λ值

        return {
            'current_lambda': self.adaptive_fusion.get_lambda(),
            'recent_lambda_mean': np.mean(recent_lambdas),
            'recent_lambda_std': np.std(recent_lambdas),
            'recent_lambda_min': np.min(recent_lambdas),
            'recent_lambda_max': np.max(recent_lambdas),
            'lambda_positive_rate': np.mean([lam > 0 for lam in recent_lambdas]),
            'lambda_negative_rate': np.mean([lam < 0 for lam in recent_lambdas]),
            'lambda_large_correction_rate': np.mean([abs(lam) > 1.0 for lam in recent_lambdas]),
            'total_recorded_lambdas': len(self._lambda_history)
        }

    def record_fusion_weights(self, lambda_info: torch.Tensor):
        """记录λ值用于监控"""
        if not hasattr(self, '_lambda_history'):
            self._lambda_history = []

        # 记录当前λ值（lambda_info[:, 1]包含λ值）
        lambda_value = lambda_info[:, 1].mean().item()
        self._lambda_history.append(lambda_value)

        # 保持历史记录长度
        if len(self._lambda_history) > 1000:
            self._lambda_history = self._lambda_history[-1000:]

    def compute_loss(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        修复：计算平衡的多目标损失函数

        Args:
            outputs: 模型输出
            targets: 真实标签

        Returns:
            损失字典
        """
        losses = {}

        # Teacher损失：直接预测目标（全局知识学习）
        if 'teacher_pred' in outputs:
            teacher_loss = F.mse_loss(outputs['teacher_pred'], targets)
            losses['teacher_loss'] = teacher_loss

        # Student损失：学习残差或直接预测
        if 'student_pred' in outputs:
            if self.residual_learning and 'teacher_pred' in outputs:
                # 修复：Student学习残差 (真实值 - Teacher预测)
                if self.global_detach:
                    # 分离Teacher梯度，Student只学习残差
                    with torch.no_grad():
                        residual_target = targets - outputs['teacher_pred']
                else:
                    # 不分离梯度，允许Student影响Teacher
                    residual_target = targets - outputs['teacher_pred']

                student_loss = F.mse_loss(outputs['student_pred'], residual_target)
            else:
                # 直接学习：Student直接学习真实值
                student_loss = F.mse_loss(outputs['student_pred'], targets)
            losses['student_loss'] = student_loss

        # 修复：添加融合损失（最终预测质量）
        if 'pred' in outputs:
            fusion_loss = F.mse_loss(outputs['pred'], targets)
            losses['fusion_loss'] = fusion_loss

        # 修复：平衡的多目标损失函数
        total_loss = 0
        if 'teacher_loss' in losses:
            total_loss += self.teacher_loss_weight * losses['teacher_loss']
        if 'student_loss' in losses:
            total_loss += self.student_loss_weight * losses['student_loss']
        if 'fusion_loss' in losses:
            total_loss += self.fusion_loss_weight * losses['fusion_loss']

        losses['total_loss'] = total_loss

        # 保留预测损失用于评估（与fusion_loss相同）
        if 'pred' in outputs:
            losses['pred_loss'] = losses.get('fusion_loss', F.mse_loss(outputs['pred'], targets))

        # 添加损失统计信息
        losses['loss_breakdown'] = {
            'teacher_weight': self.teacher_loss_weight,
            'student_weight': self.student_loss_weight,
            'fusion_weight': self.fusion_loss_weight,
            'teacher_contribution': self.teacher_loss_weight * losses.get('teacher_loss', 0),
            'student_contribution': self.student_loss_weight * losses.get('student_loss', 0),
            'fusion_contribution': self.fusion_loss_weight * losses.get('fusion_loss', 0)
        }

        return losses
    
    def teacher_only_train_step(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> float:
        """
        只训练Teacher模型的步骤
        
        Args:
            batch_x: 输入批次
            batch_y: 目标批次
            
        Returns:
            Teacher损失值
        """
        outputs = self.forward(batch_x, mode='teacher_only')
        losses = self.compute_loss(outputs, batch_y)
        return losses['teacher_loss'].item()
    
    def student_only_train_step(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> float:
        """
        只训练Student模型的步骤（基于固定的Teacher）
        
        Args:
            batch_x: 输入批次
            batch_y: 目标批次
            
        Returns:
            Student损失值
        """
        # 固定Teacher模型
        self.teacher_model.eval()
        with torch.no_grad():
            teacher_pred = self.teacher_model(batch_x)
        
        # 训练Student模型
        self.student_model.train()
        student_pred = self.student_model(batch_x, train=True)
        
        if self.residual_learning:
            # 残差学习
            residual_target = batch_y - teacher_pred
            student_loss = F.mse_loss(student_pred, residual_target)
        else:
            # 直接学习
            student_loss = F.mse_loss(student_pred, batch_y)
        
        return student_loss.item()
    
    def joint_train_step(self, batch_x: torch.Tensor, batch_y: torch.Tensor) -> Dict[str, float]:
        """
        联合训练步骤
        
        Args:
            batch_x: 输入批次
            batch_y: 目标批次
            
        Returns:
            损失字典
        """
        outputs = self.forward(batch_x, mode='training')
        losses = self.compute_loss(outputs, batch_y)
        
        return {
            'teacher_loss': losses.get('teacher_loss', torch.tensor(0.0)).item(),
            'student_loss': losses.get('student_loss', torch.tensor(0.0)).item(),
            'total_loss': losses['total_loss'].item(),
            'pred_loss': losses.get('pred_loss', torch.tensor(0.0)).item()
        }
    
    def get_teacher_parameters(self) -> Dict[str, torch.Tensor]:
        """
        获取Teacher模型参数（用于联邦学习）
        
        Returns:
            Teacher模型参数字典
        """
        return self.teacher_model.state_dict()
    
    def set_teacher_parameters(self, params: Dict[str, torch.Tensor]) -> None:
        """
        设置Teacher模型参数（来自联邦聚合）
        
        Args:
            params: Teacher模型参数字典
        """
        self.teacher_model.load_state_dict(params)
    
    def get_student_parameters(self) -> Dict[str, torch.Tensor]:
        """
        获取Student模型参数（本地保存）
        
        Returns:
            Student模型参数字典
        """
        return self.student_model.state_dict()
    
    def set_student_parameters(self, params: Dict[str, torch.Tensor]) -> None:
        """
        设置Student模型参数
        
        Args:
            params: Student模型参数字典
        """
        self.student_model.load_state_dict(params)
    
    def freeze_teacher(self) -> None:
        """冻结Teacher模型参数"""
        for param in self.teacher_model.parameters():
            param.requires_grad = False
    
    def unfreeze_teacher(self) -> None:
        """解冻Teacher模型参数"""
        for param in self.teacher_model.parameters():
            param.requires_grad = True
    
    def freeze_student(self) -> None:
        """冻结Student模型参数"""
        for param in self.student_model.parameters():
            param.requires_grad = False
    
    def unfreeze_student(self) -> None:
        """解冻Student模型参数"""
        for param in self.student_model.parameters():
            param.requires_grad = True
    
    def set_training_phase(self, phase: str) -> None:
        """
        设置训练阶段
        
        Args:
            phase: 'global_only', 'local_only', 'adaptive', 'teacher_only', 'student_only', 'joint'
        """
        self.training_phase = phase

        # 新的命名方式
        if phase in ['global_only', 'teacher_only']:
            self.unfreeze_global()
            self.freeze_local()
        elif phase in ['local_only', 'student_only']:
            self.freeze_global()
            self.unfreeze_local()
        elif phase in ['adaptive', 'joint']:
            self.unfreeze_global()
            self.unfreeze_local()
        else:
            raise ValueError(f"Unknown training phase: {phase}")
    
    def set_prediction_mode(self, mode: str) -> None:
        """
        设置预测模式
        
        Args:
            mode: 'student_only', 'teacher_student'
        """
        if mode not in ['student_only', 'teacher_student']:
            raise ValueError(f"Unknown prediction mode: {mode}")
        self.prediction_mode = mode
    
    def freeze_global(self) -> None:
        """冻结全局知识模型参数"""
        for param in self.global_model.parameters():
            param.requires_grad = False

    def unfreeze_global(self) -> None:
        """解冻全局知识模型参数"""
        for param in self.global_model.parameters():
            param.requires_grad = True

    def freeze_local(self) -> None:
        """冻结本地适应模型参数"""
        for param in self.local_model.parameters():
            param.requires_grad = False

    def unfreeze_local(self) -> None:
        """解冻本地适应模型参数"""
        for param in self.local_model.parameters():
            param.requires_grad = True

    # 向后兼容的方法
    def freeze_teacher(self) -> None:
        """冻结Teacher模型参数（向后兼容）"""
        self.freeze_global()

    def unfreeze_teacher(self) -> None:
        """解冻Teacher模型参数（向后兼容）"""
        self.unfreeze_global()

    def freeze_student(self) -> None:
        """冻结Student模型参数（向后兼容）"""
        self.freeze_local()

    def unfreeze_student(self) -> None:
        """解冻Student模型参数（向后兼容）"""
        self.unfreeze_local()

    def enable_residual_learning(self, enable: bool = True) -> None:
        """
        启用/禁用残差学习

        Args:
            enable: 是否启用残差学习
        """
        self.residual_learning = enable
    
    def get_model_info(self) -> Dict[str, any]:
        """
        获取模型信息
        
        Returns:
            模型信息字典
        """
        return {
            'training_phase': self.training_phase,
            'prediction_mode': self.prediction_mode,
            'residual_learning': self.residual_learning,
            'global_detach': self.global_detach,
            'global_params': sum(p.numel() for p in self.global_model.parameters()),
            'local_params': sum(p.numel() for p in self.local_model.parameters()),
            'fusion_params': sum(p.numel() for p in self.adaptive_fusion.parameters()),
            'total_params': sum(p.numel() for p in self.parameters())
        }
