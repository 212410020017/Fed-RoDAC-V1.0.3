"""
场景自适应融合网络
基于深度分析的系统性改进

核心特性：
1. 场景识别（稳定/波动/异常）
2. 多场景融合策略
3. 不确定性感知质量评估
4. 自适应权重约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

from models.enhanced_fusion_components import (
    EnhancedContextExtractor,
    UncertaintyAwareQualityAssessor,
    AdaptiveWeightConstraint
)


class ScenarioAdaptiveFusion(nn.Module):
    """
    场景自适应融合网络
    
    根据不同时序场景（稳定/波动/异常）采用不同的融合策略：
    - 稳定场景：Teacher主导（全局知识更可靠）
    - 波动场景：Student主导（本地适应更灵活）
    - 异常场景：平衡融合（综合两者优势）
    """
    
    def __init__(self, config):
        super(ScenarioAdaptiveFusion, self).__init__()
        
        self.config = config
        self.enc_in = config.enc_in
        self.pred_len = config.pred_len
        self.seq_len = config.seq_len
        
        # 上下文特征维度
        self.context_dim = 256
        
        # 1. 增强的上下文提取器
        self.context_extractor = EnhancedContextExtractor(
            input_dim=config.enc_in,
            hidden_dim=self.context_dim
        )
        
        # 2. 不确定性感知的质量评估器
        self.quality_assessor = UncertaintyAwareQualityAssessor(
            pred_dim=config.pred_len * config.enc_in,
            hidden_dim=128
        )
        
        # 3. 自适应权重约束
        self.weight_constraint = AdaptiveWeightConstraint(
            initial_min_weight=0.1,
            initial_max_weight=0.9
        )
        
        # 4. 场景识别器
        self.scenario_classifier = nn.Sequential(
            nn.Linear(self.context_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),  # 3种场景：稳定、波动、异常
            nn.Softmax(dim=-1)
        )
        
        # 5. 多场景融合权重生成器
        fusion_input_dim = self.context_dim + 2  # context + 2 quality scores
        
        # 稳定场景：倾向于Teacher
        self.stable_weight_generator = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 波动场景：倾向于Student
        self.volatile_weight_generator = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 异常场景：平衡融合
        self.anomaly_weight_generator = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # 6. 残差门控机制
        self.residual_gate = nn.Sequential(
            nn.Linear(config.enc_in * 2, config.enc_in),
            nn.Sigmoid()
        )
        
        # 7. 最终融合层（可选的非线性变换）
        self.final_fusion = nn.Sequential(
            nn.Linear(config.enc_in, config.enc_in),
            nn.ReLU(),
            nn.Dropout(0.05),
            nn.Linear(config.enc_in, config.enc_in)
        )
    
    def forward(self, teacher_pred: torch.Tensor, student_pred: torch.Tensor,
                context: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        场景自适应融合前向传播
        
        Args:
            teacher_pred: [batch_size, pred_len, enc_in] Teacher模型预测
            student_pred: [batch_size, pred_len, enc_in] Student模型预测
            context: [batch_size, seq_len, enc_in] 输入上下文
            
        Returns:
            fused_pred: [batch_size, pred_len, enc_in] 融合预测
            fusion_info: 融合信息字典
        """
        batch_size = teacher_pred.size(0)
        
        # ========== 步骤1: 提取上下文特征 ==========
        context_features = self.context_extractor(context)  # [B, context_dim]
        
        # ========== 步骤2: 评估预测质量 ==========
        teacher_quality, student_quality = self.quality_assessor(
            teacher_pred, student_pred
        )  # [B, 1], [B, 1]
        
        # ========== 步骤3: 识别场景类型 ==========
        scenario_probs = self.scenario_classifier(context_features)  # [B, 3]
        # scenario_probs[:, 0] = 稳定场景概率
        # scenario_probs[:, 1] = 波动场景概率
        # scenario_probs[:, 2] = 异常场景概率
        
        # ========== 步骤4: 构建融合输入 ==========
        fusion_input = torch.cat([
            context_features,
            teacher_quality,
            student_quality
        ], dim=-1)  # [B, context_dim + 2]
        
        # ========== 步骤5: 生成多场景权重 ==========
        stable_weight = self.stable_weight_generator(fusion_input)      # [B, 1]
        volatile_weight = self.volatile_weight_generator(fusion_input)  # [B, 1]
        anomaly_weight = self.anomaly_weight_generator(fusion_input)    # [B, 1]
        
        # ========== 步骤6: 场景加权融合 ==========
        # Teacher权重 = 各场景权重的加权平均
        teacher_weight = (
            scenario_probs[:, 0:1] * stable_weight +
            scenario_probs[:, 1:2] * volatile_weight +
            scenario_probs[:, 2:3] * anomaly_weight
        )  # [B, 1]
        
        # ========== 步骤7: 应用自适应约束 ==========
        teacher_weight = self.weight_constraint.apply_constraint(teacher_weight)
        student_weight = 1.0 - teacher_weight
        
        # ========== 步骤8: 基础加权融合 ==========
        teacher_weight_expanded = teacher_weight.unsqueeze(1).expand_as(teacher_pred)
        student_weight_expanded = student_weight.unsqueeze(1).expand_as(student_pred)
        
        basic_fusion = (
            teacher_weight_expanded * teacher_pred +
            student_weight_expanded * student_pred
        )  # [B, pred_len, enc_in]
        
        # ========== 步骤9: 残差门控增强 ==========
        gate_input = torch.cat([teacher_pred, student_pred], dim=-1)  # [B, pred_len, 2*enc_in]
        gate = self.residual_gate(gate_input)  # [B, pred_len, enc_in]
        
        gated_fusion = basic_fusion * gate + teacher_pred * (1 - gate)
        
        # ========== 步骤10: 最终融合层 ==========
        final_fusion = self.final_fusion(gated_fusion)
        
        # ========== 收集融合信息 ==========
        fusion_info = {
            'teacher_weight': teacher_weight,
            'student_weight': student_weight,
            'scenario_probs': scenario_probs,
            'teacher_quality': teacher_quality,
            'student_quality': student_quality,
            'stable_weight': stable_weight,
            'volatile_weight': volatile_weight,
            'anomaly_weight': anomaly_weight,
            'constraints': self.weight_constraint.get_constraints()
        }
        
        return final_fusion, fusion_info
    
    def get_constraint_penalty(self) -> torch.Tensor:
        """获取约束惩罚"""
        return self.weight_constraint.constraint_penalty()
    
    def get_fusion_statistics(self, fusion_info: Dict) -> Dict:
        """
        获取融合统计信息（用于分析和可视化）
        
        Args:
            fusion_info: forward返回的融合信息
            
        Returns:
            statistics: 统计信息字典
        """
        with torch.no_grad():
            teacher_weight = fusion_info['teacher_weight']
            scenario_probs = fusion_info['scenario_probs']
            
            statistics = {
                'teacher_weight_mean': teacher_weight.mean().item(),
                'teacher_weight_std': teacher_weight.std().item(),
                'teacher_weight_min': teacher_weight.min().item(),
                'teacher_weight_max': teacher_weight.max().item(),
                'stable_scenario_prob': scenario_probs[:, 0].mean().item(),
                'volatile_scenario_prob': scenario_probs[:, 1].mean().item(),
                'anomaly_scenario_prob': scenario_probs[:, 2].mean().item(),
                'teacher_quality_mean': fusion_info['teacher_quality'].mean().item(),
                'student_quality_mean': fusion_info['student_quality'].mean().item(),
                'constraint_min': fusion_info['constraints'][0].item(),
                'constraint_max': fusion_info['constraints'][1].item()
            }
            
        return statistics


class ScenarioAdaptiveFusionWithLoss(nn.Module):
    """
    带损失函数的场景自适应融合网络
    
    集成了融合网络和多目标损失函数
    """
    
    def __init__(self, config):
        super(ScenarioAdaptiveFusionWithLoss, self).__init__()
        
        self.config = config
        
        # 融合网络
        self.fusion_network = ScenarioAdaptiveFusion(config)
        
        # 导入多目标损失
        from models.enhanced_fusion_components import MultiObjectiveFusionLoss
        self.loss_function = MultiObjectiveFusionLoss(config)
    
    def forward(self, teacher_pred: torch.Tensor, student_pred: torch.Tensor,
                context: torch.Tensor, target: torch.Tensor = None):
        """
        前向传播（训练模式）
        
        Args:
            teacher_pred: Teacher预测
            student_pred: Student预测
            context: 输入上下文
            target: 真实值（训练时需要）
            
        Returns:
            如果target为None（推理模式）：
                fused_pred, fusion_info
            如果target不为None（训练模式）：
                fused_pred, fusion_info, loss_dict
        """
        # 融合预测
        fused_pred, fusion_info = self.fusion_network(
            teacher_pred, student_pred, context
        )
        
        if target is None:
            # 推理模式
            return fused_pred, fusion_info
        else:
            # 训练模式：计算损失
            loss_dict = self.loss_function(
                teacher_pred=teacher_pred,
                student_pred=student_pred,
                fused_pred=fused_pred,
                target=target,
                teacher_quality=fusion_info['teacher_quality'],
                student_quality=fusion_info['student_quality']
            )
            
            # 添加约束惩罚
            constraint_penalty = self.fusion_network.get_constraint_penalty()
            loss_dict['total_loss'] = loss_dict['total_loss'] + 0.01 * constraint_penalty
            loss_dict['constraint_penalty'] = constraint_penalty
            
            return fused_pred, fusion_info, loss_dict
    
    def inference(self, teacher_pred: torch.Tensor, student_pred: torch.Tensor,
                  context: torch.Tensor):
        """推理模式（不计算损失）"""
        return self.fusion_network(teacher_pred, student_pred, context)

