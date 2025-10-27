"""
Data Loader for Fed-DSOF
Adapted from Time-FFM and DSOF projects
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional, Dict, List
import warnings

warnings.filterwarnings('ignore')


class ETTDataset(Dataset):
    """
    ETT (Electricity Transforming Temperature) Dataset for time series forecasting
    """
    
    def __init__(self, config, flag: str = 'train', data_path: str = None):
        """
        Initialize ETT dataset
        
        Args:
            config: Configuration object
            flag: Dataset split ('train', 'val', 'test')
            data_path: Path to data file
        """
        assert flag in ['train', 'val', 'test'], f"Invalid flag: {flag}"
        
        self.config = config
        self.flag = flag
        self.data_path = data_path or config.data_path
        
        # Dataset parameters
        self.seq_len = config.seq_len
        self.label_len = getattr(config, 'label_len', 48)
        self.pred_len = config.pred_len
        self.features = getattr(config, 'features', 'M')  # M: multivariate, S: univariate
        self.target = getattr(config, 'target', 'OT')
        self.scale = getattr(config, 'scale', True)
        
        # Data split ratios
        self.train_ratio = getattr(config, 'train_ratio', 0.7)
        self.val_ratio = getattr(config, 'val_ratio', 0.2)
        self.test_ratio = getattr(config, 'test_ratio', 0.1)
        
        # Load and process data
        self._load_data()
        
        # Set dataset size
        self.data_len = len(self.data_x) - self.seq_len - self.pred_len + 1
    
    def _load_data(self):
        """Load and preprocess data using Time-FFM compatible splits"""
        # Read CSV file
        df_raw = pd.read_csv(self.data_path)

        # Use Time-FFM compatible data splits for fair comparison
        total_len = len(df_raw)

        # Determine dataset type from data length and config
        if 'ETTh' in self.data_path or getattr(self.config, 'freq', 'h') == 'h':
            # ETTh datasets (hourly data) - Time-FFM splits
            border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
            border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        else:
            # ETTm datasets (minute data) - Time-FFM splits
            border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
            border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]

        # Map flag to index
        type_map = {'train': 0, 'val': 1, 'test': 2}
        set_type = type_map[self.flag]

        # Define borders for current split
        border1 = border1s[set_type]
        border2 = border2s[set_type]

        # Ensure borders don't exceed data length
        border1 = min(border1, total_len - 1)
        border2 = min(border2, total_len)
        
        # Select features
        if self.features == 'M':  # Multivariate
            cols_data = df_raw.columns[1:]  # Exclude date column
            df_data = df_raw[cols_data]
        elif self.features == 'S':  # Univariate
            df_data = df_raw[[self.target]]
        else:
            raise ValueError(f"Unknown features type: {self.features}")
        
        # Data scaling
        if self.scale:
            self.scaler = StandardScaler()
            # Fit scaler on all data
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            self.scaler = None
            data = df_data.values
        
        # Extract data for current split
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        
        # Store feature dimension
        self.feature_dim = self.data_x.shape[-1]
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample
        
        Args:
            index: Sample index
            
        Returns:
            Tuple of (input_sequence, target_sequence)
        """
        # Input sequence
        s_begin = index
        s_end = s_begin + self.seq_len
        
        # Target sequence - only the prediction part
        r_begin = s_end  # Start from the end of input sequence
        r_end = r_begin + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        return torch.FloatTensor(seq_x), torch.FloatTensor(seq_y)
    
    def __len__(self) -> int:
        """Get dataset length"""
        return self.data_len
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled data
        
        Args:
            data: Scaled data
            
        Returns:
            Original scale data
        """
        if self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data
    
    def get_feature_dim(self) -> int:
        """Get feature dimension"""
        return self.feature_dim


class FederatedETTDataset:
    """
    Federated version of ETT dataset that splits data across clients
    """
    
    def __init__(self, config, num_clients: int = 4, split_method: str = 'temporal'):
        """
        Initialize federated ETT dataset
        
        Args:
            config: Configuration object
            num_clients: Number of federated clients
            split_method: Method to split data ('temporal', 'random', 'feature')
        """
        self.config = config
        self.num_clients = num_clients
        self.split_method = split_method
        
        # Load full dataset
        self.full_dataset = {
            'train': ETTDataset(config, 'train'),
            'val': ETTDataset(config, 'val'),
            'test': ETTDataset(config, 'test')
        }
        
        # Create client datasets
        self.client_datasets = self._create_client_datasets()
    
    def _create_client_datasets(self) -> List[Dict[str, Dataset]]:
        """
        Create datasets for each client
        
        Returns:
            List of client datasets
        """
        if self.split_method == 'temporal':
            return self._temporal_split()
        elif self.split_method == 'random':
            return self._random_split()
        elif self.split_method == 'feature':
            return self._feature_split()
        else:
            raise ValueError(f"Unknown split method: {self.split_method}")
    
    def _temporal_split(self) -> List[Dict[str, Dataset]]:
        """
        Split data temporally across clients
        
        Returns:
            List of client datasets
        """
        client_datasets = []
        
        for client_id in range(self.num_clients):
            client_data = {}
            
            for split in ['train', 'val', 'test']:
                full_data = self.full_dataset[split]
                
                # Calculate client's temporal slice
                total_len = len(full_data)
                client_len = total_len // self.num_clients
                start_idx = client_id * client_len
                end_idx = start_idx + client_len if client_id < self.num_clients - 1 else total_len
                
                # Create client-specific dataset
                client_dataset = ClientDataset(full_data, start_idx, end_idx)
                client_data[split] = client_dataset
            
            client_datasets.append(client_data)
        
        return client_datasets
    
    def _random_split(self) -> List[Dict[str, Dataset]]:
        """
        Split data randomly across clients
        
        Returns:
            List of client datasets
        """
        client_datasets = []
        
        for client_id in range(self.num_clients):
            client_data = {}
            
            for split in ['train', 'val', 'test']:
                full_data = self.full_dataset[split]
                
                # Random sampling
                total_len = len(full_data)
                client_len = total_len // self.num_clients
                
                # Generate random indices
                np.random.seed(42 + client_id)  # For reproducibility
                indices = np.random.choice(total_len, client_len, replace=False)
                indices = sorted(indices)
                
                # Create client-specific dataset
                client_dataset = ClientDataset(full_data, indices=indices)
                client_data[split] = client_dataset
            
            client_datasets.append(client_data)
        
        return client_datasets
    
    def _feature_split(self) -> List[Dict[str, Dataset]]:
        """
        Split data by features across clients (for multivariate data)
        
        Returns:
            List of client datasets
        """
        if self.config.features != 'M':
            raise ValueError("Feature split only supported for multivariate data")
        
        client_datasets = []
        feature_dim = self.full_dataset['train'].get_feature_dim()
        features_per_client = max(1, feature_dim // self.num_clients)
        
        for client_id in range(self.num_clients):
            client_data = {}
            
            # Calculate feature indices for this client
            start_feature = client_id * features_per_client
            end_feature = min(start_feature + features_per_client, feature_dim)
            feature_indices = list(range(start_feature, end_feature))
            
            for split in ['train', 'val', 'test']:
                full_data = self.full_dataset[split]
                
                # Create client-specific dataset with selected features
                client_dataset = ClientDataset(full_data, feature_indices=feature_indices)
                client_data[split] = client_dataset
            
            client_datasets.append(client_data)
        
        return client_datasets
    
    def get_client_datasets(self) -> List[Dict[str, Dataset]]:
        """Get client datasets"""
        return self.client_datasets
    
    def get_client_loaders(self, batch_size: int = 32, num_workers: int = 0) -> List[Dict[str, DataLoader]]:
        """
        Get data loaders for all clients
        
        Args:
            batch_size: Batch size for data loaders
            num_workers: Number of worker processes
            
        Returns:
            List of client data loaders
        """
        client_loaders = []
        
        for client_datasets in self.client_datasets:
            client_loader = {}
            
            for split, dataset in client_datasets.items():
                shuffle = (split == 'train')
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=num_workers,
                    drop_last=True
                )
                client_loader[split] = loader
            
            client_loaders.append(client_loader)
        
        return client_loaders


class ClientDataset(Dataset):
    """
    Dataset wrapper for individual clients
    """
    
    def __init__(self, base_dataset: Dataset, start_idx: int = None, end_idx: int = None,
                 indices: List[int] = None, feature_indices: List[int] = None):
        """
        Initialize client dataset
        
        Args:
            base_dataset: Base dataset to wrap
            start_idx: Start index for temporal split
            end_idx: End index for temporal split
            indices: Specific indices for random split
            feature_indices: Feature indices for feature split
        """
        self.base_dataset = base_dataset
        self.feature_indices = feature_indices
        
        if indices is not None:
            self.indices = indices
        elif start_idx is not None and end_idx is not None:
            self.indices = list(range(start_idx, min(end_idx, len(base_dataset))))
        else:
            self.indices = list(range(len(base_dataset)))
    
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item from client dataset"""
        actual_index = self.indices[index]
        seq_x, seq_y = self.base_dataset[actual_index]
        
        # Apply feature selection if specified
        if self.feature_indices is not None:
            seq_x = seq_x[:, self.feature_indices]
            seq_y = seq_y[:, self.feature_indices]
        
        return seq_x, seq_y
    
    def __len__(self) -> int:
        """Get client dataset length"""
        return len(self.indices)
