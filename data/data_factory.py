"""
Data Factory for Fed-DSOF
Creates data loaders for different datasets and federated settings
"""
import os
from typing import Dict, List, Tuple, Optional
from torch.utils.data import DataLoader

from data.data_loader import ETTDataset, FederatedETTDataset


class DataFactory:
    """
    Factory class for creating data loaders for Fed-DSOF
    """
    
    # Supported datasets
    SUPPORTED_DATASETS = {
        'ETTh1': 'dataset/ETT-small/ETTh1.csv',
        'ETTh2': 'dataset/ETT-small/ETTh2.csv',
        'ETTm1': 'dataset/ETT-small/ETTm1.csv',
        'ETTm2': 'dataset/ETT-small/ETTm2.csv',
    }
    
    @staticmethod
    def create_centralized_loaders(config) -> Dict[str, DataLoader]:
        """
        Create centralized data loaders (non-federated)
        
        Args:
            config: Configuration object
            
        Returns:
            Dictionary containing train, val, and test loaders
        """
        dataset_name = config.data_name
        
        if dataset_name not in DataFactory.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # Update data path if not specified
        if not hasattr(config, 'data_path') or config.data_path is None:
            config.data_path = DataFactory.SUPPORTED_DATASETS[dataset_name]
        
        # Create datasets
        datasets = {
            'train': ETTDataset(config, 'train'),
            'val': ETTDataset(config, 'val'),
            'test': ETTDataset(config, 'test')
        }
        
        # Create data loaders
        loaders = {}
        for split, dataset in datasets.items():
            shuffle = (split == 'train')
            batch_size = config.batch_size if split == 'train' else 1
            
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=getattr(config, 'num_workers', 0),
                drop_last=True if split == 'train' else False
            )
            loaders[split] = loader
        
        return loaders
    
    @staticmethod
    def create_federated_loaders(config, num_clients: int = 4, 
                               split_method: str = 'temporal') -> List[Dict[str, DataLoader]]:
        """
        Create federated data loaders
        
        Args:
            config: Configuration object
            num_clients: Number of federated clients
            split_method: Method to split data across clients
            
        Returns:
            List of client data loaders
        """
        dataset_name = config.data_name
        
        if dataset_name not in DataFactory.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # Update data path if not specified
        if not hasattr(config, 'data_path') or config.data_path is None:
            config.data_path = DataFactory.SUPPORTED_DATASETS[dataset_name]
        
        # Create federated dataset
        federated_dataset = FederatedETTDataset(
            config, 
            num_clients=num_clients, 
            split_method=split_method
        )
        
        # Get client data loaders
        client_loaders = federated_dataset.get_client_loaders(
            batch_size=config.batch_size,
            num_workers=getattr(config, 'num_workers', 0)
        )
        
        return client_loaders
    
    @staticmethod
    def create_data_loaders_for_clients(config, client_datasets: List[Dict]) -> List[Dict[str, DataLoader]]:
        """
        Create data loaders from pre-defined client datasets
        
        Args:
            config: Configuration object
            client_datasets: List of client datasets
            
        Returns:
            List of client data loaders
        """
        client_loaders = []
        
        for client_data in client_datasets:
            client_loader = {}
            
            for split, dataset in client_data.items():
                shuffle = (split == 'train')
                batch_size = config.batch_size if split == 'train' else 1
                
                loader = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=shuffle,
                    num_workers=getattr(config, 'num_workers', 0),
                    drop_last=True if split == 'train' else False
                )
                client_loader[split] = loader
            
            client_loaders.append(client_loader)
        
        return client_loaders
    
    @staticmethod
    def get_dataset_info(dataset_name: str) -> Dict:
        """
        Get information about a dataset
        
        Args:
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary containing dataset information
        """
        if dataset_name not in DataFactory.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # Dataset-specific information
        dataset_info = {
            'ETTh1': {
                'features': 7,
                'target': 'OT',
                'frequency': 'H',  # Hourly
                'description': 'Electricity Transforming Temperature (Hourly)',
                'default_seq_len': 96,
                'default_pred_len': 96
            },
            'ETTh2': {
                'features': 7,
                'target': 'OT',
                'frequency': 'H',
                'description': 'Electricity Transforming Temperature (Hourly)',
                'default_seq_len': 96,
                'default_pred_len': 96
            },
            'ETTm1': {
                'features': 7,
                'target': 'OT',
                'frequency': '15T',  # 15 minutes
                'description': 'Electricity Transforming Temperature (15-min)',
                'default_seq_len': 96,
                'default_pred_len': 96
            },
            'ETTm2': {
                'features': 7,
                'target': 'OT',
                'frequency': '15T',
                'description': 'Electricity Transforming Temperature (15-min)',
                'default_seq_len': 96,
                'default_pred_len': 96
            }
        }
        
        return dataset_info.get(dataset_name, {})
    
    @staticmethod
    def validate_config(config) -> None:
        """
        Validate configuration for data loading
        
        Args:
            config: Configuration object
        """
        required_attrs = ['data_name', 'seq_len', 'pred_len', 'batch_size']
        
        for attr in required_attrs:
            if not hasattr(config, attr):
                raise ValueError(f"Missing required configuration: {attr}")
        
        if config.data_name not in DataFactory.SUPPORTED_DATASETS:
            raise ValueError(f"Unsupported dataset: {config.data_name}")
        
        if config.seq_len <= 0 or config.pred_len <= 0:
            raise ValueError("seq_len and pred_len must be positive")
        
        if config.batch_size <= 0:
            raise ValueError("batch_size must be positive")
    
    @staticmethod
    def create_custom_split_loaders(config, train_ratio: float = 0.7, 
                                  val_ratio: float = 0.2, 
                                  test_ratio: float = 0.1) -> Dict[str, DataLoader]:
        """
        Create data loaders with custom split ratios
        
        Args:
            config: Configuration object
            train_ratio: Training data ratio
            val_ratio: Validation data ratio
            test_ratio: Test data ratio
            
        Returns:
            Dictionary containing data loaders
        """
        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Split ratios must sum to 1.0")
        
        # Update config with custom ratios
        config.train_ratio = train_ratio
        config.val_ratio = val_ratio
        config.test_ratio = test_ratio
        
        return DataFactory.create_centralized_loaders(config)
    
    @staticmethod
    def create_non_iid_federated_loaders(config, num_clients: int = 4, 
                                       alpha: float = 0.5) -> List[Dict[str, DataLoader]]:
        """
        Create non-IID federated data loaders using Dirichlet distribution
        
        Args:
            config: Configuration object
            num_clients: Number of federated clients
            alpha: Dirichlet concentration parameter (lower = more non-IID)
            
        Returns:
            List of client data loaders with non-IID distribution
        """
        # For time series data, we can create non-IID by:
        # 1. Temporal heterogeneity (different time periods)
        # 2. Feature heterogeneity (different feature subsets)
        # 3. Statistical heterogeneity (different data distributions)
        
        # Currently implementing temporal heterogeneity
        # Can be extended for other types of non-IID distributions
        
        return DataFactory.create_federated_loaders(
            config, 
            num_clients=num_clients, 
            split_method='temporal'
        )
    
    @staticmethod
    def get_data_statistics(config) -> Dict:
        """
        Get statistics about the dataset
        
        Args:
            config: Configuration object
            
        Returns:
            Dictionary containing data statistics
        """
        # Create a sample dataset to get statistics
        sample_dataset = ETTDataset(config, 'train')
        
        statistics = {
            'total_samples': len(sample_dataset),
            'feature_dim': sample_dataset.get_feature_dim(),
            'seq_len': config.seq_len,
            'pred_len': config.pred_len,
            'data_path': config.data_path,
            'features_type': getattr(config, 'features', 'M'),
            'target': getattr(config, 'target', 'OT'),
            'scaling': getattr(config, 'scale', True)
        }
        
        return statistics
