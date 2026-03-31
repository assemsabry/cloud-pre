import os
from huggingface_hub import snapshot_download

def download_timesfm_base():
    """
    Downloads the official google timesfm 500M 2.0 version strictly 
    utilizing HuggingFace's cached snapshot protocol ensuring data redundancy compliance.
    """
    repo_id = "google/timesfm-2.0-500m-pytorch"
    print(f"Commencing repository pull for Model Weights targeting: {repo_id}")
    try:
        download_path = snapshot_download(repo_id=repo_id)
        print("Success! TimesFM fundamental parameters downloaded securely.")
        print(f"Cached weights strictly stored alongside native Hugging Face structure at: {download_path}")
    except Exception as current_error:
        print(f"Critical execution error while downloading foundational weights: {str(current_error)}")

if __name__ == "__main__":
    download_timesfm_base()
