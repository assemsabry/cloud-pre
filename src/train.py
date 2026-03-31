import os
import argparse
import torch
import sys
import torch.multiprocessing as mp

from model import get_base_model
from data_loader import load_data
from huggingface_hub import snapshot_download

try:
    from finetuning.finetuning_torch import FinetuningConfig, TimesFMFinetuner
except ImportError:
    print("Error importing TimesFMFinetuner. Make sure the timesfm module path includes 'v1/src'.")
    sys.exit(1)

def setup_training_process(rank, world_size, model, config, train_data, val_data):
    """Distributed or single node process setup handler for the TimesFMFinetuner"""
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)

        # Set environment variables required by NCCL process group
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"

        if config.distributed and not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                backend="nccl",
                world_size=world_size,
                rank=rank
            )

        print(f"Starting finetuning process on rank {rank}...")
        finetuner = TimesFMFinetuner(model, config, rank=rank)
        
        # Initiate the training loop provided by Google
        results = finetuner.finetune(train_dataset=train_data, val_dataset=val_data)

        # Save weights on the primary node 0
        if rank == 0:
            print("Finetuning completed successfully. Saving Cloud-Pre weights...")
            save_dir = os.path.join(os.getcwd(), 'cloud-pre-model')
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, 'cloud_pre_weights.pth')
            
            # Retrieve state dict adjusting for distributed models
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            torch.save(state_dict, save_path)
            print(f"Model saved efficiently at: {save_path}")

    except Exception as current_error:
        print(f"An error occurred in process {rank}: {str(current_error)}")
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

def run_training(args):
    # Determine the number of GPUs to handle
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("Warning: No GPUs detected. Training will run on CPU, which is exceptionally slow.")
        world_size = 1

    # Print model loading sequence
    print(f"Initializing TimesFM architecture (Context: {args.context_len}, Horizon: {args.horizon_len})")
    model, tfm_config = get_base_model(context_len=args.context_len, horizon_len=args.horizon_len)
    
    # Check for original google weights
    repo_id = "google/timesfm-2.0-500m-pytorch"
    print("Loading base pre-trained Google model weights. Fetching from local cache...")
    checkpoint_path = os.path.join(snapshot_download(repo_id), "torch_model.ckpt")
    original_checkpoint = torch.load(checkpoint_path, weights_only=True)
    model.load_state_dict(original_checkpoint)

    print("Loading predictive datasets (Cloud Traces).")
    train_data, val_data = load_data(context_length=args.context_len, horizon_length=args.horizon_len)
    print(f"Dataset compiled. Training Samples: {len(train_data)} | Validation Samples: {len(val_data)}")

    # Configure Fineturner framework variables
    training_config = FinetuningConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        use_wandb=False,
        distributed=(world_size > 1),
        gpu_ids=list(range(world_size)) if world_size > 1 else [0],
        freq_type=0, # Hourly or minutely continuous logs
        use_quantile_loss=True 
    )

    if world_size > 1:
        print(f"Accelerating training process using PyTorch Multi-processing Spawn across {world_size} GPUs.")
        mp.set_start_method("spawn", force=True)
        mp.spawn(
            setup_training_process,
            args=(world_size, model, training_config, train_data, val_data),
            nprocs=world_size,
            join=True,
        )
    else:
        print("Executing training on a single GPU node. Running conventionally.")
        setup_training_process(0, 1, model, training_config, train_data, val_data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud-Pre / TimesFM Finetuning execution tool.")
    parser.add_argument("--batch_size", type=int, default=32, help="Internal training batch processing count")
    parser.add_argument("--epochs", type=int, default=5, help="Number of full dataset iterations")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Update weight scaling parameter")
    parser.add_argument("--context_len", type=int, default=512, help="Historical timestep contextual block length")
    parser.add_argument("--horizon_len", type=int, default=128, help="Forward steps targeted for structural forecasting")

    args = parser.parse_args()
    run_training(args)
