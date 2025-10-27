"""
Temporal Convolutional Network (TCN) implementation for Fed-DSOF
Adapted from DSOF project
"""
import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class Chomp1d(nn.Module):
    """Chomp1d layer to remove padding from the end of the sequence"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    Temporal block for TCN with dilated convolutions and residual connections
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # First dilated convolution
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # Second dilated convolution
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # Sequential network
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        
        # Downsample for residual connection if input and output dimensions differ
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        """Initialize weights with normal distribution"""
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        """Forward pass with residual connection"""
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """
    Temporal Convolutional Network with multiple temporal blocks
    """
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, 
                                     dilation=dilation_size,
                                     padding=(kernel_size - 1) * dilation_size, 
                                     dropout=dropout)]

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass through all temporal blocks"""
        return self.network(x)


class TCNModel(nn.Module):
    """
    Complete TCN model for time series forecasting with exponential decay weighting
    """
    def __init__(self, config, n_inputs=None, n_outputs=None, num_channels=None, 
                 kernel_size=None, dropout=None):
        super(TCNModel, self).__init__()
        
        # Model parameters
        self.n_outputs = n_outputs if n_outputs is not None else config.pred_len
        self.num_channels = num_channels if num_channels is not None else config.num_channels
        self.kernel_size = kernel_size if kernel_size is not None else config.kernel_size
        self.dropout = dropout if dropout is not None else config.dropout
        self.decay_factor = getattr(config, 'decay_factor', 0.95)
        self.pred_len = config.pred_len

        # Input channels from config
        self.n_inputs = n_inputs if n_inputs is not None else config.enc_in

        # TCN network
        self.tcn = TemporalConvNet(self.n_inputs, self.num_channels,
                                   self.kernel_size, self.dropout)

        # Output linear layer - project to pred_len * n_inputs for proper reshaping
        self.linear = nn.Linear(self.num_channels[-1], self.pred_len * self.n_inputs)

    def forward(self, x, train=True):
        """
        Forward pass with exponential decay weighting
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, n_features]
            train: Training mode flag
            
        Returns:
            Dictionary with prediction tensor
        """
        # Apply exponential weights to emphasize recent time steps
        seq_len = x.size(1)
        weights = torch.pow(self.decay_factor, 
                           torch.arange(seq_len - 1, -1, -1, device=x.device, dtype=torch.float))
        weights = weights.view(1, -1, 1)  # [1, seq_len, 1]
        x = x * weights  # Element-wise multiplication
        
        # Permute for conv1d: [batch_size, n_features, seq_len]
        x = x.permute(0, 2, 1)
        
        # Forward through TCN
        y1 = self.tcn(x)
        
        # Take the last time step
        y1 = y1[:, :, -1]
        
        # Linear projection to output dimension
        y = self.linear(y1)

        # Reshape to [batch_size, pred_len, n_features]
        y = y.view(y.size(0), self.pred_len, self.n_inputs)

        # Return in the expected format: [batch_size, pred_len, n_features]
        return {'pred': y}
