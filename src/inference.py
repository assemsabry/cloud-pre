import os
import torch
import numpy as np
import sys

# Ensuring we can find the TimesFM core architecture from the Google repo parent
# Note: User must have cloned Google TimesFM or have it in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'timesfm', 'v1', 'src')))

from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder
from timesfm import TimesFm, TimesFmCheckpoint, TimesFmHparams

class CloudPreInference:
    def __init__(self, weights_path: str, context_len: int = 512, horizon_len: int = 128):
        self.context_len = context_len
        self.horizon_len = horizon_len
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Initializing Cloud-Pre Forecasting Engine on: {self.device}")
        
        # 1. Initialize Base Architecture
        hparams = TimesFmHparams(
            backend=self.device,
            per_core_batch_size=32,
            horizon_len=horizon_len,
            context_len=context_len,
            num_layers=50,
            use_positional_embedding=False,
        )
        
        repo_id = "google/timesfm-2.0-500m-pytorch"
        tfm = TimesFm(hparams=hparams, checkpoint=TimesFmCheckpoint(huggingface_repo_id=repo_id))
        self.model = PatchedTimeSeriesDecoder(tfm._model_config)
        
        # 2. Load the Fine-tuned Weights
        if os.path.exists(weights_path):
            print(f"Loading Specialized Cloud-Pre Weights: {weights_path}")
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device, weights_only=True))
        else:
            raise FileNotFoundError(f"Weights not found at {weights_path}. Please download them from Hugging Face @ assemsabry/cloud-pre")
            
        self.model.to(self.device)
        self.model.eval()

    def forecast(self, historical_data: np.ndarray):
        """
        Takes a 1D array of historical resource usage and projects the future sequence.
        Args:
            historical_data: Numpy array of floats (Length should match context_len)
        Returns:
            Forecasted array (Length of horizon_len)
        """
        if len(historical_data) < self.context_len:
            # Padding if data is too short
            padding = np.zeros(self.context_len - len(historical_data))
            historical_data = np.concatenate([padding, historical_data])
        elif len(historical_data) > self.context_len:
            # Slicing the most recent window
            historical_data = historical_data[-self.context_len:]

        # Preparation for the Decoder
        input_tensor = torch.tensor(historical_data, dtype=torch.float32).unsqueeze(0).to(self.device)
        padd_tensor = torch.zeros_like(input_tensor)
        freq_tensor = torch.tensor([0], dtype=torch.long).to(self.device) # Standard Hourly/Minutely

        with torch.no_grad():
            # Standard TimesFM forward pass adapted for our fine-tuned weights
            output = self.model(input_tensor, padd_tensor, freq_tensor)
            # Taking the mean prediction (assuming index 0 for point forecast)
            forecasted_values = output[0, :self.horizon_len].cpu().numpy()
            
        return forecasted_values

if __name__ == "__main__":
    # Example Usage Syntax
    # Create dummy server data (Simulating CPU load)
    server_history = np.random.normal(45, 10, 512) 
    
    # Path to where you saved the weights from Kaggle
    WEIGHTS = "cloud_pre_weights.ckpt" 
    
    try:
        predictor = CloudPreInference(weights_path=WEIGHTS)
        prediction = predictor.forecast(server_history)
        
        print("\n--- Projecting Future Cloud Workload ---")
        print(f"Next 128 Intervals Forecast: {prediction[:10]} ... (Truncated)")
    except Exception as e:
        print(f"Inference stopped: {str(e)}")
        print("Note: Ensure weights are present and Google TimesFM is correctly mapped.")
