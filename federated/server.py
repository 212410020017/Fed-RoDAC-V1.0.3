"""
Fed-TSAR 智能联邦服务器实现
智能聚合全局知识模型参数，支持自适应策略
"""
import torch
import numpy as np
from typing import Dict, List, Optional, Any
from collections import OrderedDict

from models.teacher_model import GlobalKnowledgeModel


class FedTSARServer:
    """
    Fed-TSAR 智能联邦服务器

    核心特性:
    1. 只维护全局知识模型
    2. 智能聚合全局模型参数
    3. 本地适应模型保持本地化，不参与联邦聚合
    4. 支持自适应聚合策略和智能早停
    """
    
    def __init__(self, config, clients: List = None):
        """
        初始化理想联邦服务器
        
        Args:
            config: 服务器配置
            clients: 客户端列表
        """
        self.config = config
        self.clients = clients or []
        self.num_clients = len(self.clients)
        
        # 只维护全局知识模型
        self.global_model = GlobalKnowledgeModel(config).to(config.device)
        
        # 智能聚合配置
        self.aggregation_method = getattr(config, 'aggregation_method', 'adaptive')
        self.min_clients = getattr(config, 'min_clients', 1)

        # 训练历史
        self.training_history = []
        self.current_round = 0

        # 智能早停配置
        self.early_stopping_patience = getattr(config, 'early_stopping_patience', 5)
        self.best_loss = float('inf')
        self.patience_counter = 0
        self.loss_improvement_threshold = 1e-4  # 最小改进阈值

        # 自适应聚合参数
        self.client_performance_history = {}  # 记录客户端性能历史
        self.adaptive_weights = {}  # 自适应权重
        
        print(f"Ideal Federated Server initialized:")
        print(f"  Global Knowledge Model: {sum(p.numel() for p in self.global_model.parameters())} parameters")
        print(f"  Aggregation Method: {self.aggregation_method}")
        print(f"  Number of Clients: {self.num_clients}")
    
    def get_global_teacher_parameters(self) -> Dict[str, torch.Tensor]:
        """
        获取全局知识模型参数

        Returns:
            全局知识模型参数字典
        """
        return self.global_model.state_dict()
    
    def aggregate_teacher_parameters(self, client_updates: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        聚合客户端Teacher参数
        
        Args:
            client_updates: 客户端更新列表，每个包含:
                - client_id: 客户端ID
                - teacher_parameters: Teacher模型参数
                - loss: 训练损失
                - data_size: 数据大小
                
        Returns:
            聚合后的Teacher参数
        """
        if not client_updates:
            raise ValueError("No client updates provided for aggregation")
        
        print(f"Aggregating Teacher parameters from {len(client_updates)} clients...")
        
        # 提取Teacher参数和权重
        teacher_params_list = []
        client_weights = []
        
        for update in client_updates:
            teacher_params_list.append(update['teacher_parameters'])
            
            # 根据数据大小计算权重
            if self.aggregation_method == 'fedavg':
                weight = update['data_size']
            elif self.aggregation_method == 'uniform':
                weight = 1.0
            else:
                weight = update['data_size']  # 默认使用数据大小
            
            client_weights.append(weight)
        
        # 归一化权重
        total_weight = sum(client_weights)
        normalized_weights = [w / total_weight for w in client_weights]
        
        # 执行加权平均聚合
        aggregated_params = self._weighted_average_parameters(
            teacher_params_list, normalized_weights
        )
        
        # 更新全局知识模型
        self.global_model.load_state_dict(aggregated_params)
        
        # 记录聚合信息
        avg_loss = np.mean([update['loss'] for update in client_updates])
        total_data = sum([update['data_size'] for update in client_updates])
        
        print(f"  Aggregation completed:")
        print(f"    Average client loss: {avg_loss:.6f}")
        print(f"    Total data samples: {total_data}")
        print(f"    Client weights: {[f'{w:.3f}' for w in normalized_weights]}")
        
        return aggregated_params
    
    def _weighted_average_parameters(self, params_list: List[Dict[str, torch.Tensor]], 
                                   weights: List[float]) -> Dict[str, torch.Tensor]:
        """
        执行参数的加权平均
        
        Args:
            params_list: 参数字典列表
            weights: 权重列表
            
        Returns:
            加权平均后的参数字典
        """
        if len(params_list) != len(weights):
            raise ValueError("Number of parameter sets must match number of weights")
        
        # 初始化聚合参数字典
        aggregated_params = OrderedDict()
        
        # 获取参数名称
        param_names = params_list[0].keys()
        
        # 对每个参数进行加权平均
        for param_name in param_names:
            # 收集所有客户端的该参数
            param_tensors = [params[param_name] for params in params_list]
            
            # 执行加权平均
            weighted_param = torch.zeros_like(param_tensors[0])
            for tensor, weight in zip(param_tensors, weights):
                weighted_param += weight * tensor
            
            aggregated_params[param_name] = weighted_param
        
        return aggregated_params
    
    def federated_train_round(self, num_local_epochs: int = 2) -> Dict[str, float]:
        """
        执行一轮联邦训练
        
        Args:
            num_local_epochs: 本地训练轮数
            
        Returns:
            轮次结果字典
        """
        self.current_round += 1
        print(f"\n🔄 Federated Training Round {self.current_round}")
        print("-" * 60)
        
        # 1. 获取当前全局知识模型参数
        global_teacher_params = self.get_global_teacher_parameters()
        
        # 2. 客户端本地训练
        client_updates = []
        round_losses = []
        
        for client in self.clients:
            print(f"Training Client {client.client_id}...")
            
            # 本地训练
            avg_loss, updated_teacher_params = client.local_train(
                global_teacher_params=global_teacher_params,
                num_epochs=num_local_epochs
            )
            
            # 收集更新
            client_updates.append({
                'client_id': client.client_id,
                'teacher_parameters': updated_teacher_params,
                'loss': avg_loss,
                'data_size': client.get_data_size()
            })
            
            round_losses.append(avg_loss)
        
        # 3. 聚合Teacher参数
        print(f"\n🔄 Aggregating Teacher parameters...")
        aggregated_params = self.aggregate_teacher_parameters(client_updates)
        
        # 4. 计算轮次指标
        avg_round_loss = np.mean(round_losses)
        
        # 5. 记录训练历史
        round_result = {
            'round': self.current_round,
            'avg_loss': avg_round_loss,
            'client_losses': {f'client_{update["client_id"]}': update['loss'] 
                            for update in client_updates},
            'num_clients': len(client_updates),
            'total_data_size': sum(update['data_size'] for update in client_updates)
        }
        
        self.training_history.append(round_result)
        
        print(f"\n✅ Round {self.current_round} completed:")
        print(f"   Average loss: {avg_round_loss:.6f}")
        print(f"   Participating clients: {len(client_updates)}")
        
        return round_result
    
    def global_evaluate(self) -> Dict[str, float]:
        """
        全局评估（使用所有客户端的测试集）
        
        Returns:
            全局评估指标
        """
        print(f"\n📊 Global Evaluation...")
        
        global_teacher_params = self.get_global_teacher_parameters()
        # 分支加权累积
        teacher_weighted = []
        collab_weighted = []
        fusion_weighted = []
        total_samples = 0
        
        for client in self.clients:
            # 客户端本地测试（使用Student模型）
            client_metrics = client.local_test(global_teacher_params)

            client_samples = client_metrics['test_samples']
            total_samples += client_samples

            # 兼容旧格式（只有单分支）
            if 'teacher' not in client_metrics:
                teacher_weighted.append({
                    'mse': client_metrics['mse'] * client_samples,
                    'mae': client_metrics['mae'] * client_samples,
                    'rmse': client_metrics['rmse'] * client_samples
                })
                collab_weighted.append(teacher_weighted[-1])
                fusion_weighted.append(teacher_weighted[-1])
            else:
                teacher = client_metrics['teacher']
                collab = client_metrics['collab']
                fusion = client_metrics['fusion']

                teacher_weighted.append({
                    'mse': teacher['mse'] * client_samples,
                    'mae': teacher['mae'] * client_samples,
                    'rmse': teacher['rmse'] * client_samples
                })
                collab_weighted.append({
                    'mse': collab['mse'] * client_samples,
                    'mae': collab['mae'] * client_samples,
                    'rmse': collab['rmse'] * client_samples
                })
                fusion_weighted.append({
                    'mse': fusion['mse'] * client_samples,
                    'mae': fusion['mae'] * client_samples,
                    'rmse': fusion['rmse'] * client_samples
                })
        
        # 计算全局加权平均
        def average(weighted_list):
            return {
                'mse': sum(m['mse'] for m in weighted_list) / total_samples,
                'mae': sum(m['mae'] for m in weighted_list) / total_samples,
                'rmse': sum(m['rmse'] for m in weighted_list) / total_samples
            }

        teacher_avg = average(teacher_weighted) if teacher_weighted else {'mse': float('inf'), 'mae': float('inf'), 'rmse': float('inf')}
        collab_avg = average(collab_weighted) if collab_weighted else teacher_avg
        fusion_avg = average(fusion_weighted) if fusion_weighted else teacher_avg

        # 兼容字段：默认返回协作分支作为整体指标
        global_metrics = {
            'mse': collab_avg['mse'],
            'mae': collab_avg['mae'],
            'rmse': collab_avg['rmse'],
            'teacher_mse': teacher_avg['mse'],
            'teacher_mae': teacher_avg['mae'],
            'teacher_rmse': teacher_avg['rmse'],
            'fusion_mse': fusion_avg['mse'],
            'fusion_mae': fusion_avg['mae'],
            'fusion_rmse': fusion_avg['rmse'],
            'total_samples': total_samples,
            'num_clients': len(self.clients)
        }
        
        print(f"Global Evaluation Results (Collaborative default):")
        print(f"  Collab MSE: {collab_avg['mse']:.6f}, MAE: {collab_avg['mae']:.6f}")
        print(f"  Teacher MSE: {teacher_avg['mse']:.6f}, MAE: {teacher_avg['mae']:.6f}")
        print(f"  Fusion  MSE: {fusion_avg['mse']:.6f}, MAE: {fusion_avg['mae']:.6f}")
        print(f"  Total samples: {total_samples}")
        
        return global_metrics
    
    def check_early_stopping(self, current_loss: float) -> bool:
        """
        检查早停条件
        
        Args:
            current_loss: 当前损失
            
        Returns:
            是否应该早停
        """
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            self.patience_counter = 0
            return False
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.early_stopping_patience:
                print(f"Early stopping triggered after {self.patience_counter} rounds without improvement")
                return True
            return False
    
    def federated_train(self, num_communication_rounds: int, num_local_epochs: int = 2) -> Dict[str, Any]:
        """
        完整的联邦训练流程
        
        Args:
            num_communication_rounds: 通信轮次
            num_local_epochs: 本地训练轮数
            
        Returns:
            训练结果字典
        """
        print(f"🚀 Starting Ideal Federated Training")
        print(f"   Communication rounds: {num_communication_rounds}")
        print(f"   Local epochs per round: {num_local_epochs}")
        print(f"   Participating clients: {len(self.clients)}")
        print("="*80)
        
        training_results = []
        
        for round_num in range(num_communication_rounds):
            # 执行一轮训练
            round_result = self.federated_train_round(num_local_epochs)
            training_results.append(round_result)
            
            # 早停检查
            if self.check_early_stopping(round_result['avg_loss']):
                print(f"Training stopped early at round {round_num + 1}")
                break
        
        # 最终全局评估
        final_metrics = self.global_evaluate()
        
        # 汇总结果
        final_results = {
            'training_history': training_results,
            'final_metrics': final_metrics,
            'total_rounds': len(training_results),
            'early_stopped': len(training_results) < num_communication_rounds,
            'best_loss': self.best_loss,
            'global_teacher_params': self.get_global_teacher_parameters()
        }
        
        print(f"\n🎉 Ideal Federated Training Completed!")
        print(f"   Total rounds: {len(training_results)}")
        print(f"   Final global MSE: {final_metrics['mse']:.6f}")
        print(f"   Best training loss: {self.best_loss:.6f}")
        
        return final_results
    
    def save_global_teacher(self, filepath: str) -> None:
        """
        保存全局Teacher模型

        Args:
            filepath: 保存路径
        """
        # 提取config的关键参数，避免序列化整个config对象
        config_dict = {}
        if hasattr(self.config, '__dict__'):
            # 只保存基本类型的配置参数
            for key, value in self.config.__dict__.items():
                if isinstance(value, (int, float, str, bool, list, tuple, dict, type(None))):
                    config_dict[key] = value

        torch.save({
            'model_state_dict': self.global_model.state_dict(),
            'config_dict': config_dict,  # 保存配置字典而不是config对象
            'training_history': self.training_history,
            'current_round': self.current_round
        }, filepath)
        print(f"Global Teacher model saved to {filepath}")
    
    def load_global_teacher(self, filepath: str) -> None:
        """
        加载全局Teacher模型

        Args:
            filepath: 模型路径
        """
        # 使用weights_only=False以支持加载配置字典
        checkpoint = torch.load(filepath, weights_only=False)
        self.global_model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint.get('training_history', [])
        self.current_round = checkpoint.get('current_round', 0)

        # 如果有config_dict，可以选择性地恢复配置
        if 'config_dict' in checkpoint:
            config_dict = checkpoint['config_dict']
            print(f"Loaded config with {len(config_dict)} parameters")

        print(f"Global Teacher model loaded from {filepath}")
    
    def get_server_info(self) -> Dict[str, Any]:
        """
        获取服务器信息
        
        Returns:
            服务器信息字典
        """
        return {
            'num_clients': self.num_clients,
            'current_round': self.current_round,
            'aggregation_method': self.aggregation_method,
            'teacher_parameters': sum(p.numel() for p in self.global_model.parameters()),
            'training_rounds': len(self.training_history),
            'best_loss': self.best_loss,
            'patience_counter': self.patience_counter
        }
