"""
Time series decomposition blocks for Fed-DSOF
Adapted from DSOF project
"""
import torch
from torch import nn
import math


class MovingAverage(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride=1):
        super(MovingAverage, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, self.kernel_size - 1 - math.floor((self.kernel_size - 1) // 2), 1)
        end = x[:, -1:, :].repeat(1, math.floor((self.kernel_size - 1) // 2), 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class SeriesDecomposition(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size=25):
        super(SeriesDecomposition, self).__init__()
        self.moving_avg = MovingAverage(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return residual, moving_mean


class MultiSeriesDecomposition(nn.Module):
    """
    Multi-kernel series decomposition block
    """
    def __init__(self, kernel_sizes=[25, 49, 97]):
        super(MultiSeriesDecomposition, self).__init__()
        self.moving_avgs = nn.ModuleList([MovingAverage(kernel, stride=1) for kernel in kernel_sizes])
        self.layer = nn.Linear(1, len(kernel_sizes))

    def forward(self, x):
        moving_means = []
        for moving_avg in self.moving_avgs:
            moving_mean = moving_avg(x)
            moving_means.append(moving_mean.unsqueeze(-1))
        
        moving_means = torch.cat(moving_means, dim=-1)
        weights = nn.Softmax(-1)(self.layer(x.unsqueeze(-1)))
        moving_mean = torch.sum(moving_means * weights, dim=-1)
        residual = x - moving_mean
        return residual, moving_mean


class FourierDecomposition(nn.Module):
    """
    Fourier-based decomposition
    """
    def __init__(self, top_k=5):
        super(FourierDecomposition, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        # FFT
        x_ft = torch.fft.rfft(x, dim=-1)
        
        # Get top-k frequencies
        _, top_list = torch.topk(x_ft.abs(), self.top_k, dim=-1)
        x_ft = torch.zeros_like(x_ft)
        for i in range(self.top_k):
            x_ft[:, :, top_list[:, :, i]] = x_ft[:, :, top_list[:, :, i]]
        
        # IFFT
        x_trend = torch.fft.irfft(x_ft, n=x.shape[-1], dim=-1)
        x_seasonal = x - x_trend
        
        return x_seasonal, x_trend
