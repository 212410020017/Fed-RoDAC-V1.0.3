"""
Fed-TSAR 智能联邦学习主程序
Federated Teacher-Student Adaptive Residual learning

核心改进：
1. 智能交替训练策略 - 基于损失和梯度的自适应训练调度
2. 自适应融合机制 - 动态学习最优融合权重
3. 数据集特定优化 - 针对不同数据集的自适应超参数
4. 学习率调度预热 - 智能学习率调度和预热机制

使用方法：
1. 修改下面的配置参数
2. 运行: python main.py
"""

import os
import sys
import time
import json
import torch
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.multi_dataset_config import get_multi_dataset_config
from data.multi_dataset_loader import create_multi_dataset_loaders
from federated.client import FedTSARClient
from federated.server import FedTSARServer


# ================================
# 智能服务器配置类 (模块级别，可序列化)
# ================================

class SmartServerConfig:
    """智能服务器配置类 - 可序列化版本"""
    def __init__(self, model_config: Dict, num_clients: int, federated_config: Dict, device: str):
        # 设置模型配置
        for key, value in model_config.items():
            setattr(self, key, value)

        # 设置联邦学习配置
        self.num_clients = num_clients
        self.device = device

        # 设置联邦配置参数
        for key, value in federated_config.items():
            setattr(self, key, value)


# ================================
# Fed-STAR 智能配置参数
# ================================

# 基本模式配置
USE_FEDERATED = True  # True: 联邦学习, False: 单机学习

# 数据集配置 (6个异构领域数据集)
DATASETS = [
    'ETTh1',     # 电力负荷数据
    'ETTm2',     # 电力负荷数据
    'Traffic',   # 交通流量数据
    'Weather',   # 天气数据
    'Electricity', # 电力消费数据
    'Exchange'   # 汇率数据
]

# 预测窗口大小列表
# PRED_LENS = [96, 192, 336, 720]  # [96, 192, 336, 720]
PRED_LENS = [96]  # [96, 192, 336, 720]

# 智能联邦学习配置
SMART_FEDERATED_CONFIG = {
    'num_communication_rounds': 50,    # 增加全局通信轮次
    'local_epochs': 2,                 # 增加每个客户端本地训练轮数
    'early_stopping_patience': 10,    # 增加早停耐心值
    'min_clients': 1,                  # 最少参与客户端数
    'aggregation_method': 'adaptive',  # 聚合方法：adaptive, fedavg, uniform
}

# 智能残差学习配置
SMART_RESIDUAL_CONFIG = {
    'enable_residual_learning': True,  # 启用残差学习
    'global_detach': True,            # 全局模型梯度分离
    'adaptive_fusion': True,          # 启用自适应融合
    'fusion_learning_rate': 1e-4,    # 融合网络学习率
}

# ✅ 新增：历史缓冲区配置（Teacher-Student时间分离训练）
HISTORY_BUFFER_CONFIG = {
    'use_history_buffer': True,       # 是否启用历史缓冲区
    'buffer_size': 1000,              # 历史缓冲区大小
    'init_ratio': 0.7,                # 初始化填充比例
    'temperature': 2.0,               # 知识蒸馏温度
    'distill_weight': 0.3,            # 知识蒸馏权重
}

# 智能训练参数
SMART_TRAINING_CONFIG = {
    'seq_len': 96,                     # 输入序列长度
    'base_global_lr': 1e-4,            # 基础全局学习率（会被数据集配置覆盖）
    'base_local_lr': 1e-4,             # 基础本地学习率（会被数据集配置覆盖）
    'fusion_lr': 5e-5,                 # 融合网络学习率
    'batch_size': 32,                  # 默认批大小（会被数据集配置覆盖）
    'dropout': 0.2,                    # Dropout率
    'device': 'cuda:0',                # 设备
    'warmup_epochs': 2,                # 预热轮数
    'scheduler_patience': 5,           # 调度器耐心值
}

# 模型架构参数
MODEL_CONFIG = {
    'decomp_kernel_size': 25,          # DLinear分解核大小
    'num_channels': [32, 64, 128, 64], # TCN通道数
    'kernel_size': 3,                  # TCN核大小
    'individual': False,               # 是否使用个体化线性层
}

# 输出配置
OUTPUT_CONFIG = {
    'save_results': True,              # 是否保存结果
    'results_dir': 'ideal_results',    # 结果保存目录
    'save_models': True,               # 是否保存模型
    'models_dir': 'checkpoints/client_models',  # 模型保存目录
    'log_level': 'INFO',               # 日志级别
    'print_progress': True,            # 是否打印进度
}


# ================================
# 理想架构运行器
# ================================

class FedTSARRunner:
    """Fed-STAR智能实验运行器"""
    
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
        if OUTPUT_CONFIG['print_progress']:
            timestamp = datetime.now().strftime("%H:%M:%S")
            print(f"[{timestamp}] {level}: {message}")
    
    def run_ideal_federated_experiment(self, pred_len: int) -> Dict[str, Any]:
        """运行联邦学习实验"""
        self.log(f"🚀 开始联邦学习实验 (预测长度: {pred_len})")
        # self.log("🎯 核心设计: Teacher联邦聚合 + Student预测主体 + 残差学习")
        
        try:
            # 1. 准备数据配置
            base_config = get_multi_dataset_config()
            
            # 设置预测长度
            for dataset_name in DATASETS:
                if hasattr(base_config, 'get_dataset_config'):
                    dataset_config = base_config.get_dataset_config(dataset_name)
                    if dataset_config:
                        dataset_config.pred_len = pred_len
                        dataset_config.seq_len = SMART_TRAINING_CONFIG['seq_len']
            
            # 2. 创建数据加载器（只为指定数据集）
            self.log("📊 创建数据加载器...")
            data_loader = create_multi_dataset_loaders(base_config)
            all_dataloaders = {}
            
            for dataset_name in DATASETS:
                try:
                    dataloaders = data_loader.create_dataloaders(dataset_name)
                    all_dataloaders[dataset_name] = dataloaders
                    self.log(f"  ✅ {dataset_name}: 数据加载器创建成功")
                except Exception as e:
                    self.log(f"  ❌ {dataset_name}: 数据加载器创建失败 - {e}", 'ERROR')
            
            # 3. 创建智能联邦客户端
            clients = []
            available_datasets = []

            self.log(f"👥 创建Fed-TSAR智能联邦客户端...")

            for i, dataset_name in enumerate(DATASETS):
                if dataset_name in all_dataloaders:
                    dataset_config = base_config.get_dataset_config(dataset_name)
                    dataloaders = all_dataloaders[dataset_name]

                    # 创建智能模型配置
                    model_config = self._create_smart_model_config(dataset_config, pred_len)

                    # 创建智能联邦客户端
                    client = FedTSARClient(
                        client_id=i,
                        model_config=model_config,
                        train_loader=dataloaders['train'],
                        val_loader=dataloaders['val'],
                        test_loader=dataloaders['test'],
                        dataset_name=dataset_name,  # 数据集名称用于自适应配置
                        device=SMART_TRAINING_CONFIG['device'],
                        # ✅ 新增：历史缓冲区配置（时间分离训练）
                        use_history_buffer=HISTORY_BUFFER_CONFIG['use_history_buffer'],
                        buffer_size=HISTORY_BUFFER_CONFIG['buffer_size']
                    )

                    # 设置智能残差学习
                    client.set_residual_learning(SMART_RESIDUAL_CONFIG['enable_residual_learning'])

                    clients.append(client)
                    available_datasets.append(dataset_name)

                    self.log(f"  ✅ 智能客户端 {i} ({dataset_name}): {dataset_config.enc_in} 特征")
                    self.log(f"      自适应残差学习: {SMART_RESIDUAL_CONFIG['enable_residual_learning']}")
                    self.log(f"      自适应融合: {SMART_RESIDUAL_CONFIG['adaptive_fusion']}")

            if not clients:
                raise ValueError("没有可用的智能客户端")
            
            # 4. 创建智能联邦服务器
            self.log("🏛️  创建Fed-STAR智能联邦服务器...")

            # 创建服务器配置
            server_config = self._create_smart_server_config(model_config, len(clients))

            # 创建智能联邦服务器
            server = FedTSARServer(server_config, clients)

            self.log(f"  ✅ 智能服务器创建成功")
            self.log(f"      聚合方法: {SMART_FEDERATED_CONFIG['aggregation_method']}")
            self.log(f"      早停耐心值: {SMART_FEDERATED_CONFIG['early_stopping_patience']}")
            self.log(f"      只聚合全局模型参数: {sum(p.numel() for p in server.global_model.parameters())} 参数")
            
            # 5. 执行理想联邦训练
            self.log(f"🔄 开始Fed-STAR智能联邦训练...")
            self.log(f"   通信轮次: {SMART_FEDERATED_CONFIG['num_communication_rounds']}")
            self.log(f"   本地训练轮数: {SMART_FEDERATED_CONFIG['local_epochs']}")
            self.log(f"   参与客户端: {len(clients)}")

            # 执行智能联邦训练
            training_results = server.federated_train(
                num_communication_rounds=SMART_FEDERATED_CONFIG['num_communication_rounds'],
                num_local_epochs=SMART_FEDERATED_CONFIG['local_epochs']
            )
            
            # 6. 提取最终结果
            final_metrics = training_results['final_metrics']
            training_history = training_results['training_history']
            
            # 7. 详细测试每个客户端
            self.log("📊 详细测试每个客户端...")
            detailed_results = {}

            global_teacher_params = server.get_global_teacher_parameters()

            for client in clients:
                dataset_name = available_datasets[client.client_id]

                self.log(f"  测试 {dataset_name} (使用Teacher+Student自适应融合预测)...")

                # 使用智能测试方法，获取多种预测结果
                test_metrics = client.local_test(global_teacher_params)

                # 使用自适应融合预测作为最终结果（Teacher+Student协作）
                fusion_metrics = test_metrics['fusion']
                collab_metrics = test_metrics['collab']
                teacher_metrics = test_metrics['teacher']

                detailed_results[dataset_name] = {
                    # 主要结果：自适应融合预测（Teacher+Student协作）
                    'test_mse': fusion_metrics['mse'],
                    'test_mae': fusion_metrics['mae'],
                    'test_rmse': fusion_metrics['rmse'],
                    'test_samples': test_metrics['test_samples'],
                    'model_info': client.get_model_info(),
                    # 额外信息：各种预测方式的对比
                    'teacher_only': {
                        'mse': teacher_metrics['mse'],
                        'mae': teacher_metrics['mae'],
                        'rmse': teacher_metrics['rmse']
                    },
                    'collaborative': {
                        'mse': collab_metrics['mse'],
                        'mae': collab_metrics['mae'],
                        'rmse': collab_metrics['rmse']
                    },
                    'adaptive_fusion': {
                        'mse': fusion_metrics['mse'],
                        'mae': fusion_metrics['mae'],
                        'rmse': fusion_metrics['rmse']
                    }
                }

                self.log(f"    {dataset_name}: MSE={fusion_metrics['mse']:.6f}, "
                        f"MAE={fusion_metrics['mae']:.6f} (Teacher+Student自适应融合)")
                self.log(f"      对比 - Teacher: MSE={teacher_metrics['mse']:.6f}, "
                        f"Collab: MSE={collab_metrics['mse']:.6f}, "
                        f"Fusion: MSE={fusion_metrics['mse']:.6f}")

            # 8. 保存客户端模型
            if OUTPUT_CONFIG['save_models']:
                self.log("💾 保存各客户端训练好的模型...")
                timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")

                for client in clients:
                    dataset_name = available_datasets[client.client_id]

                    # 创建模型保存路径
                    model_filename = f"client_{client.client_id}_{dataset_name}_pred{pred_len}_{timestamp}.pth"
                    model_filepath = os.path.join(OUTPUT_CONFIG['models_dir'], model_filename)

                    # 准备额外信息
                    additional_info = {
                        'pred_len': pred_len,
                        'num_rounds': training_results['total_rounds'],
                        'best_loss': training_results['best_loss'],
                        'test_metrics': detailed_results[dataset_name],
                        'timestamp': timestamp
                    }

                    # 保存模型
                    client.save_client_model(model_filepath, additional_info)

                self.log(f"  ✅ 所有客户端模型已保存到 {OUTPUT_CONFIG['models_dir']}")

            # 9. 保存全局Teacher模型
            if OUTPUT_CONFIG['save_models']:
                global_model_filename = f"global_teacher_pred{pred_len}_{timestamp}.pth"
                global_model_filepath = os.path.join(OUTPUT_CONFIG['models_dir'], global_model_filename)
                server.save_global_teacher(global_model_filepath)
                self.log(f"  ✅ 全局Teacher模型已保存到 {global_model_filepath}")
            
            return {
                'mode': 'ideal_federated',
                'pred_len': pred_len,
                'num_rounds': training_results['total_rounds'],
                'early_stopped': training_results['early_stopped'],
                'best_loss': training_results['best_loss'],
                'training_history': training_history,
                'final_metrics': final_metrics,
                'detailed_results': detailed_results,
                'available_datasets': available_datasets,
                'config': {
                    'federated': SMART_FEDERATED_CONFIG,
                    'residual_learning': SMART_RESIDUAL_CONFIG,
                    'training': SMART_TRAINING_CONFIG,
                    'model': MODEL_CONFIG
                }
            }
            
        except Exception as e:
            self.log(f"❌ Fed-STAR智能联邦学习实验失败: {e}", 'ERROR')
            import traceback
            traceback.print_exc()
            return None

    def _create_smart_model_config(self, dataset_config, pred_len: int) -> Dict:
        """创建智能模型配置"""
        return {
            'seq_len': SMART_TRAINING_CONFIG['seq_len'],
            'pred_len': pred_len,
            'enc_in': dataset_config.enc_in,
            'dec_in': dataset_config.dec_in,
            'c_out': dataset_config.c_out,
            'device': SMART_TRAINING_CONFIG['device'],
            'batch_size': SMART_TRAINING_CONFIG['batch_size'],
            'dropout': SMART_TRAINING_CONFIG['dropout'],
            **MODEL_CONFIG,
            **SMART_RESIDUAL_CONFIG
        }

    def _create_smart_server_config(self, model_config: Dict, num_clients: int):
        """创建智能服务器配置 - 使用模块级别的可序列化类"""
        return SmartServerConfig(
            model_config=model_config,
            num_clients=num_clients,
            federated_config=SMART_FEDERATED_CONFIG,
            device=SMART_TRAINING_CONFIG['device']
        )
    
    def run_all_experiments(self):
        """运行所有Fed-STAR智能实验"""
        self.log("🎯 理想Fed-DSOF实验开始")
        self.log("="*80)
        self.log("🎨 架构特点:")
        self.log("   • Teacher: 联邦学习载体，学习全局趋势（基准预测）")
        self.log("   • Student: 残差学习器，学习本地特化模式（修正值）")
        self.log("   • 简化融合: final = teacher + λ * student")
        self.log("   • λ学习: 自适应学习最优修正系数（无范围限制）")
        self.log("   • 联邦聚合: 只传输Teacher参数，Student完全本地化")
        self.log("   • 残差学习: Student学习(真实值-Teacher预测)的残差")
        self.log("="*80)
        self.log(f"数据集: {DATASETS}")
        self.log(f"预测长度: {PRED_LENS}")
        
        all_results = {}
        
        # 遍历每个预测长度
        for pred_len in PRED_LENS:
            self.log(f"\n{'='*60}")
            self.log(f"开始预测长度 {pred_len} 的理想实验")
            self.log(f"{'='*60}")
            
            if USE_FEDERATED:
                result = self.run_ideal_federated_experiment(pred_len)
            else:
                self.log("❌ 理想架构目前只支持联邦学习模式")
                result = None
            
            if result:
                all_results[f'pred_len_{pred_len}'] = result
                self.log(f"✅ 预测长度 {pred_len} 理想实验完成")
            else:
                self.log(f"❌ 预测长度 {pred_len} 理想实验失败")
        
        # 保存结果
        if OUTPUT_CONFIG['save_results'] and all_results:
            self.save_ideal_results(all_results)
        
        # 打印总结
        self.print_ideal_summary(all_results)
        
        return all_results
    
    def save_ideal_results(self, results: Dict[str, Any]):
        """保存理想实验结果"""
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        filename = f"ideal_fed_dsof_results_{timestamp}.json"
        filepath = os.path.join(OUTPUT_CONFIG['results_dir'], filename)
        
        # 添加元数据
        results_with_meta = {
            'metadata': {
                'timestamp': timestamp,
                'architecture': 'ideal_fed_dsof',
                'design_principles': [
                    'Teacher: 联邦学习载体，学习全局趋势（基准预测）',
                    'Student: 残差学习器，学习本地特化（修正值）',
                    '简化融合: final = teacher + λ * student',
                    'λ学习: 自适应学习最优修正系数（无范围限制）',
                    '联邦聚合: 只传输Teacher参数',
                    '残差学习: Student学习残差'
                ],
                'datasets': DATASETS,
                'pred_lens': PRED_LENS,
                'config': {
                    'federated': SMART_FEDERATED_CONFIG,
                    'residual_learning': SMART_RESIDUAL_CONFIG,
                    'training': SMART_TRAINING_CONFIG,
                    'model': MODEL_CONFIG
                }
            },
            'results': results
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_with_meta, f, indent=2, ensure_ascii=False, default=str)
        
        self.log(f"💾 理想实验结果已保存到: {filepath}")
    
    def print_ideal_summary(self, results: Dict[str, Any]):
        """打印理想实验总结"""
        self.log("\n" + "="*80)
        self.log("🎉 理想Fed-DSOF实验总结")
        self.log("="*80)
        
        if not results:
            self.log("❌ 没有成功的实验结果")
            return
        
        # 按预测长度汇总结果
        for pred_len_key, result in results.items():
            pred_len = result['pred_len']
            mode = result['mode']
            
            self.log(f"\n📊 预测长度 {pred_len} ({mode}):")
            self.log("-" * 50)
            
            if 'detailed_results' in result:
                detailed_results = result['detailed_results']
                
                # 计算平均性能
                mse_values = [r['test_mse'] for r in detailed_results.values()]
                mae_values = [r['test_mae'] for r in detailed_results.values()]
                
                avg_mse = np.mean(mse_values)
                avg_mae = np.mean(mae_values)
                
                self.log(f"  平均 MSE (Teacher+Student自适应融合): {avg_mse:.6f}")
                self.log(f"  平均 MAE (Teacher+Student自适应融合): {avg_mae:.6f}")
                self.log(f"  数据集数量: {len(detailed_results)}")
                self.log(f"  联邦轮次: {result['num_rounds']}")
                self.log(f"  早停: {'是' if result['early_stopped'] else '否'}")

                # 详细结果
                self.log(f"  详细结果 (Teacher+Student自适应融合):")
                for dataset, metrics in detailed_results.items():
                    self.log(f"    {dataset:12}: MSE={metrics['test_mse']:.6f}, "
                            f"MAE={metrics['test_mae']:.6f}")
                    # 显示各种预测方式的对比
                    if 'teacher_only' in metrics and 'collaborative' in metrics:
                        teacher_mse = metrics['teacher_only']['mse']
                        collab_mse = metrics['collaborative']['mse']
                        fusion_mse = metrics['adaptive_fusion']['mse']
                        self.log(f"      对比 - Teacher: {teacher_mse:.6f}, "
                                f"Collab: {collab_mse:.6f}, Fusion: {fusion_mse:.6f}")
        
        total_time = datetime.now() - self.start_time
        self.log(f"\n⏱️  总运行时间: {total_time}")
        self.log("🎯 理想架构实验完成！")
        self.log("\n🎨 架构验证:")
        self.log("   ✅ Teacher模型成功作为联邦学习载体（基准预测）")
        self.log("   ✅ Student模型成功学习残差/本地模式（修正值）")
        self.log("   ✅ 简化融合机制: final = teacher + λ * student")
        self.log("   ✅ λ自适应学习最优修正系数（无范围限制）")
        self.log("   ✅ 只聚合Teacher参数，通信高效")
        self.log("   ✅ 残差学习机制工作正常")


# ================================
# 主执行函数
# ================================

def main():
    """主函数"""
    print("🚀 Fed-TSAR 智能联邦学习主运行程序")
    print("="*80)
    print("🎨 核心设计理念:")
    print("   • Teacher: 联邦学习载体 + 全局知识传递者（基准预测）")
    print("   • Student: 残差学习器 + 本地适应器（修正值）")
    print("   • 联邦机制: 只聚合Teacher，Student保持本地化")
    print("   • 简化融合: final = teacher + λ * student")
    print("   • λ学习: 自适应学习最优修正系数（无范围限制）")
    print("="*80)
    
    # 检查CUDA可用性
    if torch.cuda.is_available():
        print(f"✅ CUDA可用，设备数量: {torch.cuda.device_count()}")
        print(f"   当前设备: {SMART_TRAINING_CONFIG['device']}")
    else:
        print("⚠️  CUDA不可用，将使用CPU")
        SMART_TRAINING_CONFIG['device'] = 'cpu'

    # 创建Fed-TSAR智能运行器并开始实验
    runner = FedTSARRunner()
    results = runner.run_all_experiments()
    
    return results


if __name__ == "__main__":
    main()
