"""
Evaluation Metrics for Fed-DSOF
"""
import numpy as np
import torch
from typing import Dict, Tuple, Optional
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(predictions: np.ndarray, targets: np.ndarray, 
                     mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics
    
    Args:
        predictions: Predicted values [batch_size, seq_len, features]
        targets: True values [batch_size, seq_len, features]
        mask: Optional mask for valid values
        
    Returns:
        Dictionary containing various metrics
    """
    if mask is not None:
        predictions = predictions[mask]
        targets = targets[mask]
    else:
        predictions = predictions.flatten()
        targets = targets.flatten()
    
    # Remove any NaN or infinite values
    valid_mask = np.isfinite(predictions) & np.isfinite(targets)
    predictions = predictions[valid_mask]
    targets = targets[valid_mask]
    
    if len(predictions) == 0:
        return {
            'mse': float('inf'),
            'mae': float('inf'),
            'rmse': float('inf'),
            'mape': float('inf'),
            'mspe': float('inf'),
            'r2': -float('inf')
        }
    
    # Basic metrics
    mse = mean_squared_error(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    rmse = np.sqrt(mse)
    
    # Percentage errors
    mape = calculate_mape(targets, predictions)
    mspe = calculate_mspe(targets, predictions)
    
    # R-squared
    r2 = calculate_r2(targets, predictions)
    
    # Additional metrics
    smape = calculate_smape(targets, predictions)
    mase = calculate_mase(targets, predictions)
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'mspe': mspe,
        'r2': r2,
        'smape': smape,
        'mase': mase
    }


def calculate_mape(targets: np.ndarray, predictions: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Calculate Mean Absolute Percentage Error
    
    Args:
        targets: True values
        predictions: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MAPE value
    """
    return np.mean(np.abs((targets - predictions) / (targets + epsilon))) * 100


def calculate_mspe(targets: np.ndarray, predictions: np.ndarray, epsilon: float = 1e-8) -> float:
    """
    Calculate Mean Squared Percentage Error
    
    Args:
        targets: True values
        predictions: Predicted values
        epsilon: Small value to avoid division by zero
        
    Returns:
        MSPE value
    """
    return np.mean(((targets - predictions) / (targets + epsilon)) ** 2) * 100


def calculate_r2(targets: np.ndarray, predictions: np.ndarray) -> float:
    """
    Calculate R-squared (coefficient of determination)
    
    Args:
        targets: True values
        predictions: Predicted values
        
    Returns:
        R-squared value
    """
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    
    if ss_tot == 0:
        return 0.0
    
    return 1 - (ss_res / ss_tot)


def calculate_smape(targets: np.ndarray, predictions: np.ndarray) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error
    
    Args:
        targets: True values
        predictions: Predicted values
        
    Returns:
        sMAPE value
    """
    numerator = np.abs(targets - predictions)
    denominator = (np.abs(targets) + np.abs(predictions)) / 2
    
    # Avoid division by zero
    mask = denominator != 0
    if not np.any(mask):
        return 0.0
    
    return np.mean(numerator[mask] / denominator[mask]) * 100


def calculate_mase(targets: np.ndarray, predictions: np.ndarray, 
                  seasonal_period: int = 1) -> float:
    """
    Calculate Mean Absolute Scaled Error
    
    Args:
        targets: True values
        predictions: Predicted values
        seasonal_period: Seasonal period for naive forecast
        
    Returns:
        MASE value
    """
    if len(targets) <= seasonal_period:
        return float('inf')
    
    # Calculate naive forecast error (seasonal naive)
    naive_forecast = targets[:-seasonal_period]
    naive_error = np.mean(np.abs(targets[seasonal_period:] - naive_forecast))
    
    if naive_error == 0:
        return 0.0
    
    # Calculate forecast error
    forecast_error = np.mean(np.abs(targets - predictions))
    
    return forecast_error / naive_error


def calculate_directional_accuracy(targets: np.ndarray, predictions: np.ndarray) -> float:
    """
    Calculate directional accuracy (percentage of correct direction predictions)
    
    Args:
        targets: True values
        predictions: Predicted values
        
    Returns:
        Directional accuracy percentage
    """
    if len(targets) <= 1:
        return 0.0
    
    # Calculate direction changes
    target_directions = np.diff(targets) > 0
    pred_directions = np.diff(predictions) > 0
    
    # Calculate accuracy
    correct_directions = target_directions == pred_directions
    return np.mean(correct_directions) * 100


def calculate_quantile_loss(targets: np.ndarray, predictions: np.ndarray, 
                          quantile: float = 0.5) -> float:
    """
    Calculate quantile loss
    
    Args:
        targets: True values
        predictions: Predicted values
        quantile: Quantile level (0.5 for median)
        
    Returns:
        Quantile loss value
    """
    errors = targets - predictions
    loss = np.maximum(quantile * errors, (quantile - 1) * errors)
    return np.mean(loss)


def calculate_coverage_probability(targets: np.ndarray, lower_bounds: np.ndarray,
                                 upper_bounds: np.ndarray) -> float:
    """
    Calculate coverage probability for prediction intervals
    
    Args:
        targets: True values
        lower_bounds: Lower bounds of prediction intervals
        upper_bounds: Upper bounds of prediction intervals
        
    Returns:
        Coverage probability
    """
    coverage = (targets >= lower_bounds) & (targets <= upper_bounds)
    return np.mean(coverage)


def calculate_interval_width(lower_bounds: np.ndarray, upper_bounds: np.ndarray) -> float:
    """
    Calculate average width of prediction intervals
    
    Args:
        lower_bounds: Lower bounds of prediction intervals
        upper_bounds: Upper bounds of prediction intervals
        
    Returns:
        Average interval width
    """
    return np.mean(upper_bounds - lower_bounds)


class MetricsTracker:
    """
    Class to track metrics over time during training
    """
    
    def __init__(self):
        self.metrics_history = {}
        self.best_metrics = {}
    
    def update(self, metrics: Dict[str, float], step: int) -> None:
        """
        Update metrics for current step
        
        Args:
            metrics: Dictionary of metrics
            step: Current step/epoch
        """
        for metric_name, value in metrics.items():
            if metric_name not in self.metrics_history:
                self.metrics_history[metric_name] = []
            
            self.metrics_history[metric_name].append((step, value))
            
            # Update best metrics (lower is better for most metrics)
            if metric_name not in self.best_metrics:
                self.best_metrics[metric_name] = value
            elif value < self.best_metrics[metric_name]:
                self.best_metrics[metric_name] = value
    
    def get_best_metrics(self) -> Dict[str, float]:
        """Get best metrics achieved so far"""
        return self.best_metrics.copy()
    
    def get_latest_metrics(self) -> Dict[str, float]:
        """Get latest metrics"""
        latest_metrics = {}
        for metric_name, history in self.metrics_history.items():
            if history:
                latest_metrics[metric_name] = history[-1][1]
        return latest_metrics
    
    def get_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """
        Get summary statistics for all metrics
        
        Returns:
            Dictionary containing mean, std, min, max for each metric
        """
        summary = {}
        for metric_name, history in self.metrics_history.items():
            values = [value for _, value in history]
            if values:
                summary[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'latest': values[-1]
                }
        return summary
    
    def reset(self) -> None:
        """Reset all tracked metrics"""
        self.metrics_history = {}
        self.best_metrics = {}


def evaluate_model_performance(model, data_loader, device: str = 'cuda', 
                             criterion=None) -> Dict[str, float]:
    """
    Evaluate model performance on a dataset
    
    Args:
        model: Model to evaluate
        data_loader: Data loader for evaluation
        device: Device to run evaluation on
        criterion: Loss criterion (optional)
        
    Returns:
        Dictionary containing evaluation metrics
    """
    model.eval()
    all_predictions = []
    all_targets = []
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch_data in data_loader:
            batch_x, batch_y = batch_data
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            outputs = model(batch_x)
            predictions = outputs['pred'] if isinstance(outputs, dict) else outputs
            
            # Calculate loss if criterion provided
            if criterion is not None:
                loss = criterion(predictions, batch_y)
                total_loss += loss.item()
            
            # Store predictions and targets
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())
            num_batches += 1
    
    # Concatenate all predictions and targets
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Calculate metrics
    metrics = calculate_metrics(all_predictions, all_targets)
    
    # Add loss if available
    if criterion is not None and num_batches > 0:
        metrics['loss'] = total_loss / num_batches
    
    return metrics
