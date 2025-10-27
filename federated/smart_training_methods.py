"""
Fed-STAR智能训练方法
实现四大改进的核心训练逻辑
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple


def train_global_step(client, batch_x: torch.Tensor, batch_y: torch.Tensor) -> Tuple[Dict[str, float], float, torch.Tensor]:
    """全局模型训练步骤 - 性能优化版，返回预测结果用于缓存"""
    # 设置训练阶段
    client.model.set_training_phase('global_only')

    # 前向传播
    global_outputs = client.model.global_model(batch_x)

    # 处理输出格式
    if isinstance(global_outputs, dict):
        global_pred = global_outputs['pred']
    else:
        global_pred = global_outputs

    # 计算损失
    global_loss = client.criterion(global_pred, batch_y)

    # 反向传播
    client.global_optimizer.zero_grad()
    global_loss.backward()

    # 计算梯度范数并进行更保守的梯度裁剪
    grad_norm = torch.nn.utils.clip_grad_norm_(client.model.global_model.parameters(), max_norm=0.5)

    client.global_optimizer.step()

    return {
        'global_loss': global_loss.item(),
        'total_loss': global_loss.item()
    }, grad_norm.item(), global_pred.detach()


def train_local_step(client, batch_x: torch.Tensor, batch_y: torch.Tensor,
                     cached_global_pred: torch.Tensor = None) -> Tuple[Dict[str, float], float, torch.Tensor]:
    """
    本地模型训练步骤（纯残差学习）- 性能优化版

    ✅ 修复：移除知识蒸馏，避免与残差学习目标矛盾
    - 残差学习目标：Student学习修正 S ≈ Y - T
    - 知识蒸馏目标：Student不偏离Teacher S ≈ 0
    - 两者矛盾，导致Student只学习到部分残差，使协同效果变差

    Args:
        client: 客户端对象
        batch_x: 输入批次
        batch_y: 目标批次
        cached_global_pred: 缓存的全局预测
    """
    # 设置训练阶段
    client.model.set_training_phase('local_only')

    # ⚡ 性能优化：使用缓存的全局预测或在no_grad下计算
    if cached_global_pred is not None:
        global_pred = cached_global_pred
    else:
        # 使用 no_grad 避免不必要的梯度计算，节省内存和计算时间
        with torch.no_grad():
            global_outputs = client.model.global_model(batch_x)
            if isinstance(global_outputs, dict):
                global_pred = global_outputs['pred']
            else:
                global_pred = global_outputs

    # 本地模型前向传播
    local_outputs = client.model.local_model(batch_x, train=True)
    if isinstance(local_outputs, dict):
        local_pred = local_outputs['pred']
    else:
        local_pred = local_outputs

    # 计算本地模型损失
    if client.residual_learning:
        # ✅ 纯残差学习：Student学习完整的残差修正
        # Student目标：学习 S ≈ Y - T，使得 T + S ≈ Y
        residual_target = batch_y - global_pred
        local_loss = client.criterion(local_pred, residual_target)

        # ❌ 已删除知识蒸馏：在残差学习中，蒸馏与修正目标矛盾
        # 原因：
        # - 残差学习要求：S ≈ Y - T（Student修正Teacher的错误）
        # - 知识蒸馏要求：T + S ≈ T，即 S ≈ 0（Student不偏离Teacher）
        # - 两者矛盾导致Student只学习到部分残差，协同效果变差
    else:
        # 直接学习：本地模型直接学习真实值
        local_loss = client.criterion(local_pred, batch_y)

    # 反向传播
    client.local_optimizer.zero_grad()
    local_loss.backward()

    # 计算梯度范数并进行更保守的梯度裁剪
    grad_norm = torch.nn.utils.clip_grad_norm_(client.model.local_model.parameters(), max_norm=0.5)

    client.local_optimizer.step()

    return {
        'local_loss': local_loss.item(),
        'total_loss': local_loss.item()
    }, grad_norm.item(), local_pred.detach()


def train_fusion_step(client, batch_x: torch.Tensor, batch_y: torch.Tensor,
                     cached_global_pred: torch.Tensor = None,
                     cached_local_pred: torch.Tensor = None) -> Dict[str, float]:
    """
    自适应融合网络训练步骤 - 修复版

    ✅ 关键修复：Fusion接收两个完整预测，而不是Teacher预测+残差
    这样Fusion学习的是如何在两个完整方案之间融合，而不是处理混合语义的输入
    """
    # ⚡ 性能优化：优先使用缓存的预测结果，避免重复前向传播
    if cached_global_pred is not None and cached_local_pred is not None:
        teacher_pred = cached_global_pred
        student_residual = cached_local_pred
    else:
        # 如果没有缓存，则重新计算（固定模型参数）
        with torch.no_grad():
            global_outputs = client.model.global_model(batch_x)
            local_outputs = client.model.local_model(batch_x, train=False)

            if isinstance(global_outputs, dict):
                teacher_pred = global_outputs['pred']
            else:
                teacher_pred = global_outputs

            if isinstance(local_outputs, dict):
                student_residual = local_outputs['pred']
            else:
                student_residual = local_outputs

    # ✅ 关键修复：将残差转换为完整预测
    if client.residual_learning:
        student_full_pred = teacher_pred + student_residual  # Student的完整预测
    else:
        student_full_pred = student_residual

    # ✅ 修复后：Fusion接收两个完整预测
    # 这样Fusion学习的是：如何在Teacher和Student两个完整方案之间融合
    fused_pred, _ = client.model.adaptive_fusion(
        teacher_pred,      # Teacher的完整预测
        student_full_pred, # Student的完整预测（不是残差！）
        context=batch_x
    )

    # 计算融合损失
    fusion_loss = client.criterion(fused_pred, batch_y)

    # 反向传播
    client.fusion_optimizer.zero_grad()
    fusion_loss.backward()
    client.fusion_optimizer.step()

    return {
        'fusion_loss': fusion_loss.item(),
        'total_loss': fusion_loss.item(),
        'lambda': client.model.adaptive_fusion.get_lambda()
    }


def adaptive_predict(client, batch_x: torch.Tensor) -> torch.Tensor:
    """
    自适应预测方法 - 修复版

    ✅ 修复：传入两个完整预测给Fusion，而不是Teacher预测+残差
    """
    client.model.eval()

    with torch.no_grad():
        if client.model.prediction_mode == 'adaptive_fusion':
            # 获取Teacher和Student预测
            global_outputs = client.model.global_model(batch_x)
            local_outputs = client.model.local_model(batch_x, train=False)

            if isinstance(global_outputs, dict):
                teacher_pred = global_outputs['pred']
            else:
                teacher_pred = global_outputs

            if isinstance(local_outputs, dict):
                student_residual = local_outputs['pred']
            else:
                student_residual = local_outputs

            # ✅ 关键修复：转换为完整预测
            if client.residual_learning:
                student_full_pred = teacher_pred + student_residual
            else:
                student_full_pred = student_residual

            # ✅ 修复后：传入两个完整预测
            final_pred, _ = client.model.adaptive_fusion(
                teacher_pred,      # Teacher完整预测
                student_full_pred, # Student完整预测
                context=batch_x
            )

            return final_pred
        else:
            # 默认预测模式：直接返回Collaborative预测
            if client.residual_learning:
                global_outputs = client.model.global_model(batch_x)
                local_outputs = client.model.local_model(batch_x, train=False)

                if isinstance(global_outputs, dict):
                    global_pred = global_outputs['pred']
                else:
                    global_pred = global_outputs

                if isinstance(local_outputs, dict):
                    local_pred = local_outputs['pred']
                else:
                    local_pred = local_outputs

                return global_pred + local_pred
            else:
                local_outputs = client.model.local_model(batch_x, train=False)
                if isinstance(local_outputs, dict):
                    return local_outputs['pred']
                else:
                    return local_outputs


def get_model_parameters(client) -> Dict[str, torch.Tensor]:
    """获取全局模型参数用于联邦聚合"""
    return client.model.get_global_parameters()


def set_model_parameters(client, global_params: Dict[str, torch.Tensor]):
    """设置全局模型参数"""
    client.model.set_global_parameters(global_params)


def calculate_adaptive_loss_weights(client, global_loss: float, local_loss: float, 
                                  fusion_loss: float) -> Tuple[float, float, float]:
    """计算自适应损失权重"""
    # 基于损失大小动态调整权重
    total_loss = global_loss + local_loss + fusion_loss
    
    if total_loss > 0:
        global_weight = global_loss / total_loss
        local_weight = local_loss / total_loss
        fusion_weight = fusion_loss / total_loss
        
        # 归一化
        total_weight = global_weight + local_weight + fusion_weight
        if total_weight > 0:
            global_weight /= total_weight
            local_weight /= total_weight
            fusion_weight /= total_weight
    else:
        # 默认权重
        global_weight = client.dataset_config.get('fusion_alpha', 0.5)
        local_weight = 1.0 - global_weight
        fusion_weight = 0.1
    
    return global_weight, local_weight, fusion_weight


def update_training_strategy(client, epoch: int, global_loss_history: list, 
                           local_loss_history: list):
    """更新训练策略"""
    # 基于历史损失调整训练比例
    if len(global_loss_history) >= 5 and len(local_loss_history) >= 5:
        avg_global_loss = np.mean(global_loss_history[-5:])
        avg_local_loss = np.mean(local_loss_history[-5:])
        
        # 动态调整训练比例
        if avg_global_loss > avg_local_loss * 1.2:
            # 全局模型需要更多训练
            client.dataset_config['training_ratio'] = min(0.8, client.dataset_config['training_ratio'] + 0.1)
        elif avg_local_loss > avg_global_loss * 1.2:
            # 本地模型需要更多训练
            client.dataset_config['training_ratio'] = max(0.2, client.dataset_config['training_ratio'] - 0.1)
    
    # 更新智能调度器的参数
    client.model.training_scheduler.loss_threshold = max(0.05, 0.1 - epoch * 0.01)
    client.model.training_scheduler.grad_threshold = max(0.05, 0.1 - epoch * 0.01)


def print_training_summary(client, epoch: int, global_losses: list, local_losses: list, 
                         fusion_losses: list):
    """打印训练摘要"""
    avg_global_loss = np.mean(global_losses) if global_losses else 0.0
    avg_local_loss = np.mean(local_losses) if local_losses else 0.0
    avg_fusion_loss = np.mean(fusion_losses) if fusion_losses else 0.0
    
    print(f"Client {client.client_id} Epoch {epoch} Summary:")
    print(f"  Global Loss: {avg_global_loss:.6f} (LR: {client.global_scheduler.get_lr():.6f})")
    print(f"  Local Loss: {avg_local_loss:.6f} (LR: {client.local_scheduler.get_lr():.6f})")
    print(f"  Fusion Loss: {avg_fusion_loss:.6f} (LR: {client.fusion_scheduler.get_lr():.6f})")
    print(f"  Training Ratio: {client.dataset_config['training_ratio']:.2f}")
