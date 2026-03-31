import os
import torch
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download

from model import get_base_model, load_local_weights
from data_loader import load_data

def evaluate_model():
    """Evaluate the trained Cloud-Pre weights on validation datasets via plotted metrics."""
    # Obtain Model Architecture mapping
    context_len = 512
    horizon_len = 128
    print("Initiating Patched Decoder mapping (Architecting memory sizes).")
    model, tfm_config = get_base_model(context_len=context_len, horizon_len=horizon_len)
    
    # Check if a custom-trained Cloud-Pre model exists
    weights_path = os.path.join(os.getcwd(), 'cloud-pre-model', 'cloud_pre_weights.pth')
    if not os.path.exists(weights_path):
        print(f"Error: Custom weights for Cloud-Pre not found at {weights_path}.")
        print("Please run `python src/train.py` before executing the evaluation script.")
        return
        
    print(f"Loading custom fine-tuned weights representing Cloud Workloads configurations.")
    model = load_local_weights(model, weights_path)
    model.eval()

    # Load synthetic or actual validation sequences
    _, val_dataset = load_data(context_length=context_len, horizon_length=horizon_len)
    x_context, x_padding, freq, x_future = val_dataset[0]
    
    # Reshape and tensor allocations (Batch dimensions)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    x_context = x_context.unsqueeze(0).to(device)
    x_padding = x_padding.unsqueeze(0).to(device)
    freq = freq.unsqueeze(0).to(device)
    x_future = x_future.unsqueeze(0).to(device)
    
    print("Executing sequential inference (Forecasting context into the horizon)...")
    with torch.no_grad():
        predictions = model(x_context, x_padding.float(), freq)
        # Slicing for mean statistical approximations
        predictions_mean = predictions[..., 0]
        last_patch_pred = predictions_mean[:, -1, :] 

    # Plot comparisons via isolated numpy evaluations
    context_vals = x_context[0].cpu().numpy()
    future_vals = x_future[0].cpu().numpy()
    pred_vals = last_patch_pred[0].cpu().numpy()
    
    plt.figure(figsize=(14, 7))
    plt.plot(range(context_len), context_vals, label="Historical Training Data", color="blue", linewidth=1.5)
    plt.plot(range(context_len, context_len + horizon_len), future_vals, label="Actual Ground Truth", color="green", linestyle="--", linewidth=2)
    plt.plot(range(context_len, context_len + horizon_len), pred_vals, label="Cloud-Pre Prediction", color="red", linewidth=2)
    
    plt.xlabel("Server Operations (Hourly Time Steps)")
    plt.ylabel("System Resource Consumption (%)")
    plt.title("Cloud-Pre vs Ground Truth Cloud Server Telemetry")
    plt.legend()
    plt.grid(True)
    
    # Save plotting artifacts rather than interactive UI
    save_path = "evaluation_output.png"
    plt.savefig(save_path)
    print(f"Output evaluation generated successfully globally as: {save_path}")
    plt.close()

if __name__ == "__main__":
    evaluate_model()
