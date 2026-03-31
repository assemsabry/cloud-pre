import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class CloudTimeSeriesDataset(Dataset):
    """
    Dataset loader for Cloud Workload timeseries data.
    Takes historical telemetry (e.g. CPU percentages).
    Converts them into past patches and future forecasting paths.
    """
    def __init__(self, series: np.ndarray, context_length: int, horizon_length: int, freq_type: int = 0):
        self.series = series
        self.context_length = context_length
        self.horizon_length = horizon_length
        self.freq_type = freq_type
        
        self.samples = []
        self._prepare_data()

    def _prepare_data(self):
        """Prepare inputs by building sliding windows"""
        total_len = self.context_length + self.horizon_length
        if len(self.series) < total_len:
            raise ValueError(f"Series length {len(self.series)} is strictly less than needed {total_len}.")

        for start_idx in range(len(self.series) - total_len + 1):
            end_idx = start_idx + self.context_length
            x_context = self.series[start_idx:end_idx]
            x_future = self.series[end_idx:end_idx + self.horizon_length]
            self.samples.append((x_context, x_future))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        x_ctx, x_fut = self.samples[index]
        x_context_t = torch.tensor(x_ctx, dtype=torch.float32)
        x_future_t = torch.tensor(x_fut, dtype=torch.float32)
        
        input_padding = torch.zeros_like(x_context_t)
        freq = torch.tensor([self.freq_type], dtype=torch.long)
        
        return x_context_t, input_padding, freq, x_future_t

def generate_dummy_cloud_data(size=10000):
    """Generates synthetic cloud usage workload traces for testing purposes"""
    time_steps = np.linspace(0, 200, size)
    # Sinusoidal baseline pattern indicating daily peaks, with gaussian noise representing jitter.
    cpu_usage = np.abs(np.sin(time_steps) * 40 + np.random.normal(10, 5, size))
    cpu_usage = np.clip(cpu_usage, 0, 100) # CPU limit 0 to 100%
    return cpu_usage

def load_data(context_length=512, horizon_length=128, test_split=0.2):
    """
    Returns the train and validation dataloaders for the model.
    In real usage, replace 'generate_dummy_cloud_data' with pandas read_csv for target files.
    """
    data = generate_dummy_cloud_data()
    
    split_idx = int(len(data) * (1 - test_split))
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    train_dataset = CloudTimeSeriesDataset(train_data, context_length, horizon_length)
    val_dataset = CloudTimeSeriesDataset(val_data, context_length, horizon_length)
    
    return train_dataset, val_dataset
