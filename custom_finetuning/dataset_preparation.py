import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class CustomTimeSeriesDataset(Dataset):
    """
    Generic dataset container converting 1-Dimensional time-series inputs 
    to patched contextual frames mapped directly to TimesFM's architectural constraints.
    """
    def __init__(self, raw_sequence: np.ndarray, context_length: int, horizon_length: int, freq_type: int = 0):
        self.series = raw_sequence
        self.context_length = context_length
        self.horizon_length = horizon_length
        self.freq_type = freq_type
        self.sample_windows = []
        self._construct_windows()

    def _construct_windows(self):
        """Build sliding window blocks representing memory (context) vs targets (horizon)."""
        window_size = self.context_length + self.horizon_length
        if len(self.series) < window_size:
            raise ValueError(f"Array length ({len(self.series)}) must be greater than context + horizon size ({window_size}).")

        for start_index in range(len(self.series) - window_size + 1):
            end_index = start_index + self.context_length
            x_context = self.series[start_index:end_index]
            x_future = self.series[end_index:end_index + self.horizon_length]
            self.sample_windows.append((x_context, x_future))

    def __len__(self):
        return len(self.sample_windows)

    def __getitem__(self, sequence_idx):
        historical_target, future_target = self.sample_windows[sequence_idx]
        
        # Casting types exactly as the model expects
        tensor_historical = torch.tensor(historical_target, dtype=torch.float32)
        tensor_future = torch.tensor(future_target, dtype=torch.float32)
        tensor_padding = torch.zeros_like(tensor_historical)
        tensor_frequency = torch.tensor([self.freq_type], dtype=torch.long)
        
        return tensor_historical, tensor_padding, tensor_frequency, tensor_future

def ingest_csv_data(filepath: str, target_column: str, context_length: int, horizon_length: int):
    """
    Utility function demonstrating standard ingestion mechanics for generic CSV data formats.
    """
    print(f"Loading raw external dataset from: {filepath}")
    dataframe = pd.read_csv(filepath)
    
    # Simple data cleaning procedures
    dataframe = dataframe.dropna(subset=[target_column])
    
    # Extract structural sequence as pure array structure
    target_series = dataframe[target_column].values
    
    dataset_adapter = CustomTimeSeriesDataset(
        raw_sequence=target_series,
        context_length=context_length,
        horizon_length=horizon_length,
        freq_type=0
    )
    
    return dataset_adapter
