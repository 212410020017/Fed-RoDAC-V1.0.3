"""
非联邦环境下的非对称协作和自适应融合网络验证脚本

本脚本使用联邦学习客户端侧的训练与验证逻辑，
在非联邦环境下验证每个数据集上的性能。

核心特性：
1. 使用FedTSARClient的训练逻辑（Teacher-Student架构）
2. 不进行联邦聚合，每个数据集独立训练
3. 验证非对称协作（Teacher+Student）性能
4. 验证自适应融合网络性能
5. 对比Teacher-only、Adaptive Fusion两种预测方式
"""

import os
import sys
import json
import torch
import numpy as np
from datetime import datetime
from typing import Dict, List, Any
from tqdm import tqdm

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.multi_dataset_config import get_multi_dataset_config
from data.multi_dataset_loader import create_multi_dataset_loaders
from federated.client import FedTSARClient


# ================================
# 配置参数
# ================================

# 数据集配置
DATASETS = [
    'ETTh1',
    'ETTm2',
    'Traffic',
    'Weather',
    'Electricity',
    'Exchange'
]

# 预测窗口大小列表
PRED_LENS = [96, 192, 336, 720]

# 训练配置
TRAINING_CONFIG = {
    'seq_len': 96,
    'num_epochs': 100,              # 非联邦环境下的训练轮数
    'early_stopping_patience': 10,  # 早停耐心值
    'batch_size': 32,
    'dropout': 0.2,
    'device': 'cuda:0',
}

# 模型架构参数
MODEL_CONFIG = {
    'decomp_kernel_size': 25,
    'num_channels': [32, 64, 128, 64],
    'kernel_size': 3,
    'individual': False,
}

# 残差学习配置
RESIDUAL_CONFIG = {
    'enable_residual_learning': True,
    'global_detach': True,
    'adaptive_fusion': True,
    'fusion_learning_rate': 1e-4,
}

# ✅ 新增：历史缓冲区配置（Teacher-Student时间分离训练）
HISTORY_BUFFER_CONFIG = {
    'use_history_buffer': True,       # 是否启用历史缓冲区
    'buffer_size': 1000,              # 历史缓冲区大小
    'init_ratio': 0.7,                # 初始化填充比例
    'temperature': 2.0,               # 知识蒸馏温度
    'distill_weight': 0.3,            # 知识蒸馏权重
}

# 输出配置
OUTPUT_CONFIG = {
    'save_results': True,
    'results_dir': 'centralized_results',
    'save_models': True,
    'models_dir': 'checkpoints/centralized_models',
    'log_level': 'INFO',
}


# ================================
# 非联邦验证运行器
# ================================

class CentralizedValidator:
    """非联邦环境验证器"""
    
    def __init__(self):
        self.results = {}
        self.start_time = datetime.now()
        
        # 创建结果目录
        if OUTPUT_CONFIG['save_results']:
            os.makedirs(OUTPUT_CONFIG['results_dir'], exist_ok=True)
        
        # 创建模型保存目录
        if OUTPUT_CONFIG['save_models']:
            os.makedirs(OUTPUT_CONFIG['models_dir'], exist_ok=True)
    
    def log(self, message: str, level: str = 'INFO'):
        """日志输出"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {level}: {message}")
    
    def train_single_dataset(self, dataset_name: str, pred_len: int) -> Dict[str, Any]:
        """在单个数据集上训练和验证"""
        self.log(f"🚀 开始训练数据集: {dataset_name} (预测长度: {pred_len})")
        
        try:
            # 1. 准备数据配置
            base_config = get_multi_dataset_config()
            dataset_config = base_config.get_dataset_config(dataset_name)
            
            if dataset_config is None:
                self.log(f"❌ 数据集 {dataset_name} 配置不存在", 'ERROR')
                return None
            
            # 设置预测长度
            dataset_config.pred_len = pred_len
            dataset_config.seq_len = TRAINING_CONFIG['seq_len']
            
            # 2. 创建数据加载器
            self.log(f"📊 创建数据加载器...")
            data_loader = create_multi_dataset_loaders(base_config)
            dataloaders = data_loader.create_dataloaders(dataset_name)
            
            # 3. 创建模型配置
            model_config = self._create_model_config(dataset_config, pred_len)
            
            # 4. 创建客户端（使用联邦学习的客户端逻辑）
            self.log(f"🔧 创建Fed-TSAR模型...")
            client = FedTSARClient(
                client_id=0,
                model_config=model_config,
                train_loader=dataloaders['train'],
                val_loader=dataloaders['val'],
                test_loader=dataloaders['test'],
                dataset_name=dataset_name,
                device=TRAINING_CONFIG['device'],
                # ✅ 新增：历史缓冲区配置（时间分离训练）
                use_history_buffer=HISTORY_BUFFER_CONFIG['use_history_buffer'],
                buffer_size=HISTORY_BUFFER_CONFIG['buffer_size']
            )
            
            # 设置残差学习
            client.set_residual_learning(RESIDUAL_CONFIG['enable_residual_learning'])
            
            self.log(f"  ✅ 模型创建成功")
            self.log(f"      特征数: {dataset_config.enc_in}")
            self.log(f"      残差学习: {RESIDUAL_CONFIG['enable_residual_learning']}")
            self.log(f"      自适应融合: {RESIDUAL_CONFIG['adaptive_fusion']}")
            
            # 5. 训练模型（非联邦，不传入全局参数）
            self.log(f"🔄 开始训练...")
            training_history = self._train_with_early_stopping(
                client, 
                dataloaders['val'],
                num_epochs=TRAINING_CONFIG['num_epochs'],
                patience=TRAINING_CONFIG['early_stopping_patience']
            )
            
            # 6. 测试模型
            self.log(f"📊 测试模型性能...")
            test_metrics = client.local_test(global_teacher_params=None)
            
            # 提取各种预测方式的结果
            teacher_metrics = test_metrics['teacher']
            fusion_metrics = test_metrics['fusion']

            self.log(f"  Teacher-only: MSE={teacher_metrics['mse']:.6f}, MAE={teacher_metrics['mae']:.6f}")
            self.log(f"  Adaptive Fusion: MSE={fusion_metrics['mse']:.6f}, MAE={fusion_metrics['mae']:.6f}")
            
            # 7. 保存模型
            if OUTPUT_CONFIG['save_models']:
                timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
                model_filename = f"{dataset_name}_pred{pred_len}_{timestamp}.pth"
                model_filepath = os.path.join(OUTPUT_CONFIG['models_dir'], model_filename)
                
                additional_info = {
                    'dataset_name': dataset_name,
                    'pred_len': pred_len,
                    'num_epochs': training_history['total_epochs'],
                    'best_val_loss': training_history['best_val_loss'],
                    'test_metrics': test_metrics,
                    'timestamp': timestamp
                }
                
                client.save_client_model(model_filepath, additional_info)
                self.log(f"  💾 模型已保存: {model_filepath}")
            
            # 8. 返回结果
            return {
                'dataset_name': dataset_name,
                'pred_len': pred_len,
                'training_history': training_history,
                'test_metrics': test_metrics,
                'teacher_only': teacher_metrics,
                'adaptive_fusion': fusion_metrics,
                'model_info': client.get_model_info()
            }
            
        except Exception as e:
            self.log(f"❌ 训练失败: {e}", 'ERROR')
            import traceback
            traceback.print_exc()
            return None
    
    def _train_with_early_stopping(self, client, val_loader, num_epochs: int, patience: int) -> Dict:
        """
        带早停的训练（优化版 + 知识蒸馏）

        改进：
        1. 批量训练策略
        2. 知识蒸馏机制
        """
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []

        for epoch in range(num_epochs):
            # 训练一个epoch（使用优化的批量训练 + 知识蒸馏）
            avg_train_loss, _ = client.smart_local_train(
                global_params=None,
                num_epochs=1
            )

            # 验证
            val_loss = self._validate(client, val_loader)

            train_losses.append(avg_train_loss)
            val_losses.append(val_loss)

            self.log(f"  Epoch {epoch+1}/{num_epochs}: Train Loss={avg_train_loss:.6f}, Val Loss={val_loss:.6f}")

            # 早停检查
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                self.log(f"  ⏹️  早停触发 (Epoch {epoch+1})")
                break

        return {
            'total_epochs': epoch + 1,
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'early_stopped': patience_counter >= patience
        }
    
    def _validate(self, client, val_loader) -> float:
        """验证模型"""
        client.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                # ✅ 优化：使用non_blocking加速GPU数据传输
                batch_x = batch_x.to(client.device, non_blocking=True)
                batch_y = batch_y.to(client.device, non_blocking=True)
                
                # 使用融合预测 - mode='inference' 而不是 train=False
                outputs = client.model(batch_x, mode='inference')
                pred = outputs['pred']
                
                loss = torch.nn.functional.mse_loss(pred, batch_y)
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else float('inf')

    def _create_model_config(self, dataset_config, pred_len: int) -> Dict:
        """创建模型配置"""
        return {
            'seq_len': TRAINING_CONFIG['seq_len'],
            'pred_len': pred_len,
            'enc_in': dataset_config.enc_in,
            'dec_in': dataset_config.dec_in,
            'c_out': dataset_config.c_out,
            'device': TRAINING_CONFIG['device'],
            'batch_size': TRAINING_CONFIG['batch_size'],
            'dropout': TRAINING_CONFIG['dropout'],
            **MODEL_CONFIG,
            **RESIDUAL_CONFIG
        }

    def run_all_experiments(self):
        """运行所有数据集的实验"""
        self.log("🎯 非联邦环境验证开始")
        self.log("="*80)
        self.log("🎨 验证目标:")
        self.log("   • Teacher模型: 全局知识学习（基准预测）")
        self.log("   • Student模型: 残差学习（修正值）")
        self.log("   • 自适应融合: final = teacher + λ * student")
        self.log("   • 对比两种预测方式: Teacher-only, Adaptive Fusion")
        self.log("="*80)
        self.log(f"数据集: {DATASETS}")
        self.log(f"预测长度: {PRED_LENS}")

        all_results = {}

        # 遍历每个预测长度
        for pred_len in PRED_LENS:
            self.log(f"\n{'='*60}")
            self.log(f"预测长度: {pred_len}")
            self.log(f"{'='*60}")

            pred_len_results = {}

            # 遍历每个数据集
            for dataset_name in DATASETS:
                self.log(f"\n{'-'*40}")
                result = self.train_single_dataset(dataset_name, pred_len)

                if result:
                    pred_len_results[dataset_name] = result
                    self.log(f"✅ {dataset_name} 完成")
                else:
                    self.log(f"❌ {dataset_name} 失败")

            all_results[f'pred_len_{pred_len}'] = pred_len_results

        # 保存结果
        if OUTPUT_CONFIG['save_results'] and all_results:
            self.save_results(all_results)

        # 打印总结
        self.print_summary(all_results)

        return all_results

    def save_results(self, results: Dict[str, Any]):
        """保存实验结果"""
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        filename = f"centralized_validation_results_{timestamp}.json"
        filepath = os.path.join(OUTPUT_CONFIG['results_dir'], filename)

        # 添加元数据
        results_with_meta = {
            'metadata': {
                'timestamp': timestamp,
                'mode': 'centralized_validation',
                'description': '非联邦环境下的非对称协作和自适应融合网络验证',
                'architecture': {
                    'teacher': 'GlobalKnowledgeModel - 全局知识学习（基准预测）',
                    'student': 'LocalAdaptiveModel - 残差学习（修正值）',
                    'fusion': 'AdaptiveFusionNetwork - final = teacher + λ * student'
                },
                'datasets': DATASETS,
                'pred_lens': PRED_LENS,
                'config': {
                    'training': TRAINING_CONFIG,
                    'model': MODEL_CONFIG,
                    'residual': RESIDUAL_CONFIG
                }
            },
            'results': results
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_with_meta, f, indent=2, ensure_ascii=False, default=str)

        self.log(f"💾 结果已保存到: {filepath}")

        # 同时保存CSV格式的汇总结果
        self.save_summary_csv(results, timestamp)

    def save_summary_csv(self, results: Dict[str, Any], timestamp: str):
        """保存CSV格式的汇总结果"""
        import pandas as pd

        summary_data = []

        for pred_len_key, pred_len_results in results.items():
            pred_len = int(pred_len_key.split('_')[-1])

            for dataset_name, dataset_result in pred_len_results.items():
                if dataset_result is None:
                    continue

                # 提取指标
                teacher = dataset_result['teacher_only']
                fusion = dataset_result['adaptive_fusion']

                summary_data.append({
                    'Dataset': dataset_name,
                    'PredLen': pred_len,
                    'Teacher_MSE': teacher['mse'],
                    'Teacher_MAE': teacher['mae'],
                    'Teacher_RMSE': teacher['rmse'],
                    'Fusion_MSE': fusion['mse'],
                    'Fusion_MAE': fusion['mae'],
                    'Fusion_RMSE': fusion['rmse'],
                    'Epochs': dataset_result['training_history']['total_epochs'],
                    'BestValLoss': dataset_result['training_history']['best_val_loss'],
                    'EarlyStopped': dataset_result['training_history']['early_stopped']
                })

        df = pd.DataFrame(summary_data)
        csv_filename = f"centralized_validation_summary_{timestamp}.csv"
        csv_filepath = os.path.join(OUTPUT_CONFIG['results_dir'], csv_filename)
        df.to_csv(csv_filepath, index=False)

        self.log(f"💾 CSV汇总已保存到: {csv_filepath}")

    def print_summary(self, results: Dict[str, Any]):
        """打印实验总结"""
        self.log("\n" + "="*80)
        self.log("🎉 非联邦环境验证总结")
        self.log("="*80)

        if not results:
            self.log("❌ 没有成功的实验结果")
            return

        # 按预测长度汇总结果
        for pred_len_key, pred_len_results in results.items():
            pred_len = int(pred_len_key.split('_')[-1])

            self.log(f"\n📊 预测长度 {pred_len}:")
            self.log("-" * 50)

            # 收集所有数据集的指标
            teacher_mses = []
            fusion_mses = []

            for dataset_name, dataset_result in pred_len_results.items():
                if dataset_result is None:
                    continue

                teacher = dataset_result['teacher_only']
                fusion = dataset_result['adaptive_fusion']

                teacher_mses.append(teacher['mse'])
                fusion_mses.append(fusion['mse'])

                self.log(f"  {dataset_name:12}:")
                self.log(f"    Teacher-only:     MSE={teacher['mse']:.6f}, MAE={teacher['mae']:.6f}")
                self.log(f"    Adaptive Fusion:  MSE={fusion['mse']:.6f}, MAE={fusion['mae']:.6f}")
                self.log(f"    训练轮数: {dataset_result['training_history']['total_epochs']}")

            # 计算平均性能
            if teacher_mses:
                self.log(f"\n  平均性能:")
                self.log(f"    Teacher-only:     MSE={np.mean(teacher_mses):.6f}")
                self.log(f"    Adaptive Fusion:  MSE={np.mean(fusion_mses):.6f}")
                self.log(f"    成功数据集数量: {len(teacher_mses)}/{len(DATASETS)}")

        total_time = datetime.now() - self.start_time
        self.log(f"\n⏱️  总运行时间: {total_time}")
        self.log("🎯 非联邦环境验证完成！")
        self.log("\n🎨 验证结论:")
        self.log("   ✅ Teacher模型作为基准预测器")
        self.log("   ✅ Student模型学习残差/修正值")
        self.log("   ✅ 自适应融合网络动态学习最优融合系数λ")
        self.log("   ✅ 三种预测方式性能对比完成")


# ================================
# 主执行函数
# ================================

def main():
    """主函数"""
    print("🚀 非联邦环境下的非对称协作和自适应融合网络验证")
    print("="*80)
    print("🎨 验证目标:")
    print("   • 使用联邦学习客户端侧的训练与验证逻辑")
    print("   • 在非联邦环境下验证每个数据集的性能")
    print("   • 验证Teacher-Student非对称协作机制")
    print("   • 验证自适应融合网络性能")
    print("   • 对比三种预测方式: Teacher-only, Collaborative, Adaptive Fusion")
    print("="*80)

    # 检查CUDA可用性
    if torch.cuda.is_available():
        print(f"✅ CUDA可用，设备数量: {torch.cuda.device_count()}")
        print(f"   当前设备: {TRAINING_CONFIG['device']}")
    else:
        print("⚠️  CUDA不可用，将使用CPU")
        TRAINING_CONFIG['device'] = 'cpu'

    # 创建验证器并开始实验
    validator = CentralizedValidator()
    results = validator.run_all_experiments()

    return results


if __name__ == "__main__":
    main()


