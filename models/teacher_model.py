"""
Global Knowledge Model for Fed-STAR
基于时序分解的全局知识学习模型
"""
import torch
import torch.nn as nn
from models.blocks.decomposition import SeriesDecomposition


class GlobalKnowledgeModel(nn.Module):
    """
    全局知识学习模型

    通过时序分解学习跨数据集的共同模式：
    1. 分解时序为季节性和趋势成分
    2. 对各成分进行线性变换预测
    3. 作为联邦学习的载体传递全局知识
    """
    
    def __init__(self, config, input_len=None):
        super(GlobalKnowledgeModel, self).__init__()
        
        # Model parameters
        self.seq_len = input_len if input_len is not None else config.seq_len
        self.pred_len = config.pred_len
        self.individual = getattr(config, 'individual', False)  # DSOF默认使用False
        self.channels = config.enc_in
        
        # Decomposition kernel size
        kernel_size = getattr(config, 'decomp_kernel_size', 25)
        self.decomposition = SeriesDecomposition(kernel_size)
        
        # Linear layers for seasonal and trend components
        if self.individual:
            # Individual linear layers for each channel
            self.Linear_Seasonal = nn.ModuleList()
            self.Linear_Trend = nn.ModuleList()
            
            for i in range(self.channels):
                self.Linear_Seasonal.append(nn.Linear(self.seq_len, self.pred_len))
                self.Linear_Trend.append(nn.Linear(self.seq_len, self.pred_len))
        else:
            # Shared linear layers across all channels
            self.Linear_Seasonal = nn.Linear(self.seq_len, self.pred_len)
            self.Linear_Trend = nn.Linear(self.seq_len, self.pred_len)
    
    def forward(self, x):
        """
        Forward pass of DLinear teacher model
        
        Args:
            x: Input tensor of shape [Batch, Input length, Channel]
            
        Returns:
            Dictionary containing prediction tensor of shape [Batch, Output length, Channel]
        """
        # Decompose input into seasonal and trend components
        seasonal_init, trend_init = self.decomposition(x)
        
        # Permute for linear layers: [Batch, Channel, Input length]
        seasonal_init = seasonal_init.permute(0, 2, 1)
        trend_init = trend_init.permute(0, 2, 1)
        
        if self.individual:
            # Process each channel individually
            seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.pred_len],
                                        dtype=seasonal_init.dtype).to(seasonal_init.device)
            trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.pred_len],
                                     dtype=trend_init.dtype).to(trend_init.device)
            
            for i in range(self.channels):
                seasonal_output[:, i, :] = self.Linear_Seasonal[i](seasonal_init[:, i, :])
                trend_output[:, i, :] = self.Linear_Trend[i](trend_init[:, i, :])
        else:
            # Process all channels together
            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
        
        # Combine seasonal and trend components
        x = seasonal_output + trend_output
        
        # Return in the expected format: [Batch, Output length, Channel]
        return {'pred': x.permute(0, 2, 1)}
    
    def get_decomposition_components(self, x):
        """
        Get the decomposed seasonal and trend components
        
        Args:
            x: Input tensor of shape [Batch, Input length, Channel]
            
        Returns:
            Tuple of (seasonal, trend) components
        """
        seasonal, trend = self.decomposition(x)
        return seasonal, trend
    
    def get_future_prediction(self, pred, k=1):
        """
        Get future prediction for TD learning
        
        Args:
            pred: Prediction tensor
            k: Number of future steps
            
        Returns:
            Future prediction tensor
        """
        if k >= pred.shape[1]:
            return pred
        return pred[:, -k:, :]


class TeacherModelWrapper(nn.Module):
    """
    Wrapper for teacher model to provide additional functionality
    """
    
    def __init__(self, config, input_len=None):
        super(TeacherModelWrapper, self).__init__()
        self.model = DLinearTeacher(config, input_len)
        self.config = config
        
    def forward(self, x):
        """Forward pass through teacher model"""
        return self.model(x)
    
    def get_parameters(self):
        """Get model parameters for federated aggregation"""
        return self.model.state_dict()
    
    def set_parameters(self, parameters):
        """Set model parameters from federated aggregation"""
        self.model.load_state_dict(parameters)
    
    def get_gradients(self):
        """Get model gradients"""
        gradients = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                gradients[name] = param.grad.clone()
        return gradients
    
    def freeze_parameters(self):
        """Freeze all model parameters"""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def unfreeze_parameters(self):
        """Unfreeze all model parameters"""
        for param in self.model.parameters():
            param.requires_grad = True
