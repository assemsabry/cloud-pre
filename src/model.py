import os
import torch
from huggingface_hub import snapshot_download
import sys

# Ensure timesfm is installed or accessible via PYTHONPATH prior to execution
try:
    from timesfm import TimesFm, TimesFmCheckpoint, TimesFmHparams
    from timesfm.pytorch_patched_decoder import PatchedTimeSeriesDecoder
except ImportError:
    print("Error: Could not import 'timesfm'. Please make sure the official Google TimesFM repository is cloned and installed.")
    sys.exit(1)

def get_base_model(context_len=512, horizon_len=128):
    """
    Instantiates the Google TimesFM Patched Decoder architecture 
    with the required hyperparameters suited for high-frequency cloud forecasting.
    It returns the architecture instance and its config structure.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hparams = TimesFmHparams(
        backend=device,
        per_core_batch_size=32,
        horizon_len=horizon_len,
        num_layers=50,
        use_positional_embedding=False,
        context_len=context_len,
    )
    
    repo_id = "google/timesfm-2.0-500m-pytorch"
    print(f"Loading Base Configuration from: {repo_id}")
    tfm = TimesFm(hparams=hparams, checkpoint=TimesFmCheckpoint(huggingface_repo_id=repo_id))
    
    tfm_config = tfm._model_config
    model = PatchedTimeSeriesDecoder(tfm_config)
    
    return model, tfm_config

def load_local_weights(model, weights_path):
    """Loads custom fine-tuned weights (e.g. Cloud-Pre) into the instantiated Patched Decoder"""
    if os.path.exists(weights_path):
        print(f"Loading finetuned weights from: {weights_path}")
        state_dict = torch.load(weights_path, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(f"Weights file not found at {weights_path}")
    
    return model

