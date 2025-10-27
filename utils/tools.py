"""
Utility tools for Fed-DSOF
"""
import os
import json
import pickle
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Any, Tuple
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler


class StandardScaler:
    """Standard scaler for time series data"""
    
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0
    
    def fit(self, data: np.ndarray):
        """Fit scaler to data"""
        self.mean = data.mean(0)
        self.std = data.std(0)
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted scaler"""
        if torch.is_tensor(data):
            mean = torch.from_numpy(self.mean).type_as(data).to(data.device)
            std = torch.from_numpy(self.std).type_as(data).to(data.device)
            return (data - mean) / std
        else:
            return (data - self.mean) / self.std
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform scaled data"""
        if torch.is_tensor(data):
            mean = torch.from_numpy(self.mean).type_as(data).to(data.device)
            std = torch.from_numpy(self.std).type_as(data).to(data.device)
            return data * std + mean
        else:
            return data * self.std + self.mean


def save_config(config, filepath: str):
    """Save configuration to file"""
    config_dict = config.to_dict() if hasattr(config, 'to_dict') else vars(config)
    
    # Convert non-serializable objects to strings
    serializable_config = {}
    for key, value in config_dict.items():
        if isinstance(value, (str, int, float, bool, list, dict, type(None))):
            serializable_config[key] = value
        else:
            serializable_config[key] = str(value)
    
    with open(filepath, 'w') as f:
        json.dump(serializable_config, f, indent=2)


def load_config(filepath: str) -> Dict:
    """Load configuration from file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def save_results(results: Dict, filepath: str):
    """Save experiment results"""
    # Convert numpy arrays to lists for JSON serialization
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, dict):
            serializable_results[key] = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                                       for k, v in value.items()}
        else:
            serializable_results[key] = value
    
    with open(filepath, 'w') as f:
        json.dump(serializable_results, f, indent=2)


def load_results(filepath: str) -> Dict:
    """Load experiment results"""
    with open(filepath, 'r') as f:
        return json.load(f)


def create_visualization_plots(training_history: Dict, save_dir: str = None):
    """Create visualization plots for training results"""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Global and Validation Loss
    ax1 = axes[0, 0]
    rounds = range(1, len(training_history['global_losses']) + 1)
    ax1.plot(rounds, training_history['global_losses'], label='Global Loss', marker='o')
    ax1.plot(rounds, training_history['validation_losses'], label='Validation Loss', marker='s')
    ax1.set_xlabel('Round')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: Client Loss Distribution
    ax2 = axes[0, 1]
    if 'client_losses' in training_history:
        client_losses_flat = []
        for round_losses in training_history['client_losses']:
            client_losses_flat.extend(round_losses)
        
        ax2.hist(client_losses_flat, bins=20, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Loss')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Client Loss Distribution')
        ax2.grid(True)
    
    # Plot 3: Aggregation Time
    ax3 = axes[1, 0]
    if 'aggregation_times' in training_history:
        ax3.plot(rounds, training_history['aggregation_times'], marker='d', color='green')
        ax3.set_xlabel('Round')
        ax3.set_ylabel('Time (seconds)')
        ax3.set_title('Aggregation Time per Round')
        ax3.grid(True)
    
    # Plot 4: Loss Convergence
    ax4 = axes[1, 1]
    ax4.semilogy(rounds, training_history['global_losses'], label='Global Loss', marker='o')
    ax4.semilogy(rounds, training_history['validation_losses'], label='Validation Loss', marker='s')
    ax4.set_xlabel('Round')
    ax4.set_ylabel('Loss (log scale)')
    ax4.set_title('Loss Convergence (Log Scale)')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'training_plots.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, 'training_plots.pdf'), bbox_inches='tight')
    
    plt.show()


def create_metrics_comparison_plot(metrics_dict: Dict[str, Dict], save_dir: str = None):
    """Create comparison plot for different methods"""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Extract metrics
    methods = list(metrics_dict.keys())
    metric_names = ['mse', 'mae', 'rmse', 'mape']
    
    # Create subplot for each metric
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    
    for i, metric in enumerate(metric_names):
        ax = axes[i]
        values = [metrics_dict[method].get(f'avg_{metric}', 0) for method in methods]
        errors = [metrics_dict[method].get(f'std_{metric}', 0) for method in methods]
        
        bars = ax.bar(methods, values, yerr=errors, capsize=5, alpha=0.7)
        ax.set_ylabel(metric.upper())
        ax.set_title(f'{metric.upper()} Comparison')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    
    plt.show()


def analyze_client_performance(client_summaries: Dict, save_dir: str = None):
    """Analyze and visualize client performance"""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Extract client data
    client_ids = []
    teacher_losses = []
    student_losses = []
    fusion_losses = []
    
    for client_id, summary in client_summaries.items():
        client_ids.append(client_id)
        teacher_losses.append(summary.get('teacher_losses_mean', 0))
        student_losses.append(summary.get('student_losses_mean', 0))
        fusion_losses.append(summary.get('fusion_losses_mean', 0))
    
    # Create performance comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Loss comparison across clients
    x = np.arange(len(client_ids))
    width = 0.25
    
    ax1.bar(x - width, teacher_losses, width, label='Teacher Loss', alpha=0.8)
    ax1.bar(x, student_losses, width, label='Student Loss', alpha=0.8)
    ax1.bar(x + width, fusion_losses, width, label='Fusion Loss', alpha=0.8)
    
    ax1.set_xlabel('Client')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss Comparison Across Clients')
    ax1.set_xticks(x)
    ax1.set_xticklabels(client_ids)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Client performance distribution
    all_losses = teacher_losses + student_losses + fusion_losses
    ax2.boxplot([teacher_losses, student_losses, fusion_losses], 
                labels=['Teacher', 'Student', 'Fusion'])
    ax2.set_ylabel('Loss')
    ax2.set_title('Loss Distribution by Model Type')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'client_performance.png'), dpi=300, bbox_inches='tight')
    
    plt.show()


def create_prediction_visualization(predictions: np.ndarray, targets: np.ndarray, 
                                  timestamps: Optional[List] = None, 
                                  feature_names: Optional[List] = None,
                                  save_dir: str = None):
    """Create visualization of predictions vs targets"""
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Select a subset for visualization
    n_samples = min(200, predictions.shape[0])
    pred_subset = predictions[:n_samples]
    target_subset = targets[:n_samples]
    
    if timestamps is None:
        timestamps = range(n_samples)
    else:
        timestamps = timestamps[:n_samples]
    
    # If multivariate, select first few features
    if len(pred_subset.shape) > 2:
        n_features = min(3, pred_subset.shape[-1])
        pred_subset = pred_subset[:, :, :n_features]
        target_subset = target_subset[:, :, :n_features]
    else:
        n_features = 1
    
    fig, axes = plt.subplots(n_features, 1, figsize=(15, 4 * n_features))
    if n_features == 1:
        axes = [axes]
    
    for i in range(n_features):
        ax = axes[i]
        
        if len(pred_subset.shape) > 2:
            pred_feature = pred_subset[:, -1, i]  # Last time step
            target_feature = target_subset[:, -1, i]
        else:
            pred_feature = pred_subset[:, i] if pred_subset.shape[1] > i else pred_subset.flatten()
            target_feature = target_subset[:, i] if target_subset.shape[1] > i else target_subset.flatten()
        
        ax.plot(timestamps, target_feature, label='True', linewidth=2, alpha=0.8)
        ax.plot(timestamps, pred_feature, label='Predicted', linewidth=2, alpha=0.8)
        
        feature_name = feature_names[i] if feature_names and i < len(feature_names) else f'Feature {i+1}'
        ax.set_title(f'Prediction vs True Values - {feature_name}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'predictions_visualization.png'), dpi=300, bbox_inches='tight')
    
    plt.show()


def generate_experiment_report(results: Dict, save_dir: str):
    """Generate comprehensive experiment report"""
    os.makedirs(save_dir, exist_ok=True)
    
    report_path = os.path.join(save_dir, 'experiment_report.md')
    
    with open(report_path, 'w') as f:
        f.write("# Fed-DSOF Experiment Report\n\n")
        
        # Experiment info
        f.write("## Experiment Information\n")
        f.write(f"- **Experiment Name**: {results.get('experiment_name', 'N/A')}\n")
        f.write(f"- **Dataset**: {results.get('config', {}).get('data_name', 'N/A')}\n")
        f.write(f"- **Number of Clients**: {results.get('config', {}).get('num_clients', 'N/A')}\n")
        f.write(f"- **Fusion Mode**: {results.get('config', {}).get('fusion_mode', 'N/A')}\n")
        f.write(f"- **Split Method**: {results.get('config', {}).get('split_method', 'N/A')}\n\n")
        
        # Training summary
        training_summary = results.get('training_summary', {})
        f.write("## Training Summary\n")
        f.write(f"- **Total Rounds**: {training_summary.get('total_rounds', 'N/A')}\n")
        f.write(f"- **Best Validation Loss**: {training_summary.get('best_validation_loss', 'N/A'):.6f}\n")
        f.write(f"- **Final Global Loss**: {training_summary.get('final_global_loss', 'N/A'):.6f}\n")
        f.write(f"- **Training Time**: {training_summary.get('training_time', 'N/A'):.2f} seconds\n\n")
        
        # Test metrics
        test_metrics = results.get('test_metrics', {})
        f.write("## Test Results\n")
        f.write("| Metric | Value |\n")
        f.write("|--------|-------|\n")
        for metric, value in test_metrics.items():
            f.write(f"| {metric} | {value:.6f} |\n")
        f.write("\n")
        
        # Configuration details
        config = results.get('config', {})
        f.write("## Configuration Details\n")
        f.write("```json\n")
        f.write(json.dumps(config, indent=2))
        f.write("\n```\n")
    
    print(f"Experiment report saved to: {report_path}")


def check_system_requirements():
    """Check system requirements and dependencies"""
    print("Checking system requirements...")
    
    # Check Python version
    import sys
    print(f"Python version: {sys.version}")
    
    # Check PyTorch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
    
    # Check other dependencies
    dependencies = ['numpy', 'pandas', 'sklearn', 'matplotlib', 'seaborn']
    for dep in dependencies:
        try:
            module = __import__(dep)
            version = getattr(module, '__version__', 'Unknown')
            print(f"{dep} version: {version}")
        except ImportError:
            print(f"{dep}: Not installed")
    
    print("System check completed.")


def setup_experiment_environment(experiment_name: str, base_dir: str = 'experiments'):
    """Setup experiment environment with proper directory structure"""
    experiment_dir = os.path.join(base_dir, experiment_name)
    
    # Create directories
    dirs_to_create = [
        experiment_dir,
        os.path.join(experiment_dir, 'logs'),
        os.path.join(experiment_dir, 'checkpoints'),
        os.path.join(experiment_dir, 'results'),
        os.path.join(experiment_dir, 'plots')
    ]
    
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"Experiment environment setup completed: {experiment_dir}")
    return experiment_dir
