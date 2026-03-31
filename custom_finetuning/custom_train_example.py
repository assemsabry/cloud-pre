import os
import torch
import sys

from dataset_preparation import ingest_csv_data

# Linking the TimesFM source directories mapped conventionally inside the main Google repository
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'timesfm', 'v1', 'src')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from finetuning.finetuning_torch import FinetuningConfig, TimesFMFinetuner
from model import get_base_model
from huggingface_hub import snapshot_download

def run_custom_training():
    """
    Main training sequence utilizing your dynamically generated custom dataset.
    This script is purposefully documented structurally for advanced modifications.
    """
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"Hardware capability registered. Active GPUs: {gpu_count}")
    else:
        gpu_count = 0
        print("Warning: Running on a CPU environment. Extremely slow performance expected.")

    # 1. Provide a dummy path or replace with your downloaded custom dataset
    raw_dataset_file = "my_custom_domain_dataset.csv"
    target_metric = "daily_user_active_sessions"
    
    # 2. Assign Time-Series Horizons
    past_length = 512    # How many past observations the model analyzes
    future_length = 128  # How many future steps the model aims to construct
    
    if os.path.exists(raw_dataset_file):
        print(f"Found target CSV dataset map. Initializing.")
        custom_dataset = ingest_csv_data(filepath=raw_dataset_file, target_column=target_metric, context_length=past_length, horizon_length=future_length)
    else:
        print(f"Warning: {raw_dataset_file} not found. Ensure you place your CSV target correctly inside the directory.")
        print("Aborting training sequence until the CSV file is detected.")
        return

    # Split dataset into training versus validation proportions
    # Using 80 percent for training and 20 for algorithmic validation
    split_index = int(len(custom_dataset.sample_windows) * 0.8)
    train_split, val_split = torch.utils.data.random_split(custom_dataset, [split_index, len(custom_dataset) - split_index])
    
    # Load foundational structure
    try:
        model, _ = get_base_model(context_len=past_length, horizon_len=future_length)
        
        repo_id = "google/timesfm-2.0-500m-pytorch"
        checkpoint_path = os.path.join(snapshot_download(repo_id), "torch_model.ckpt")
        model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    except Exception as e:
        print("Initialization failed: Expected TimesFM backend repository mapping is missing.")
        print(f"System Message: {str(e)}")
        return
        
    training_rules = FinetuningConfig(
        batch_size=16,          # Modify this strictly based upon available VRAM
        num_epochs=5,           # Iteration rounds across dataset structures
        learning_rate=3e-5,     # Aggressively low learning rate prevents catastrophic forgetting
        use_wandb=False,
        distributed=(gpu_count > 1),
        gpu_ids=list(range(gpu_count)) if gpu_count > 1 else [0],
        freq_type=0             # Modify to 1 or 2 matching dataset frequency (Hourly/Daily/Monthly)
    )

    print("Commencing custom fine-tuning procedure...")
    
    # Note: If distributed processing across several GPUs is desired, wrap Finetuner inside torch.mp.spawn natively
    finetuner = TimesFMFinetuner(model, training_rules, rank=0)
    
    finetune_results = finetuner.finetune(train_dataset=train_split, val_dataset=val_split)
    
    print("\nCustom training complete.")
    
    # Saving Weights Locally
    save_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'cloud-pre-model', 'custom_weights.pth'))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    torch.save(state_dict, save_path)
    
    print(f"Your bespoke fine-tuned weights have been archived at: {save_path}")
    print("Execute the standard model API code to inference utilizing your newly stored configurations.")

if __name__ == "__main__":
    run_custom_training()
