# Cloud-Pre

Cloud-Pre is a specialized open-source Time-Series Foundation Model (TSFM) tailored for forecasting high-frequency cloud computing resources such as CPU, RAM, and Network workloads. This project aims to bring proactive Auto-scaling and advanced Anomaly Detection to production environments by fine-tuning Google's official TimesFM-2.0-500M model.

## Author Information
Developed by **Assem Sabry**
- Role: 18 years old AI Engineer & Researcher
- Portfolio: [https://assem.cloud/](https://assem.cloud/)
- LinkedIn: [https://www.linkedin.com/in/assem7/](https://www.linkedin.com/in/assem7/)

## Project Overview

The traditional reactive approach to scaling cloud resources often leads to service outages during sudden traffic spikes, or excessive costs when idle resources are left running. Cloud-Pre predicts the server load in advance (up to 128 intervals into the future), empowering infrastructure to scale proactively based on predictive intelligence.

### Technical Specifications
- Base Framework: Google Research's TimesFM Decoder-Only Architecture
- Base Weights: google/timesfm-2.0-500m-pytorch
- Context Window: 512 chronological time steps
- Horizon Window: 128 forward prediction steps
- Finetuning Paradigm: Full-parameter Finetuning via Distributed Data Parallel (DDP)

## Repository Structure

- `src/`: Core Python modules for data loading, model instantiation, training loops, and evaluation.
- `scripts/`: Utility scripts for downloading the base Google model and environment setup.
- `notebooks/`: Kaggle/Jupyter-friendly training files meant for cloud execution (Support for Dual-T4).
- `data/`: Directory reserved for holding local target prediction datasets.

## Quick Start

### 1. Installation
Install the required dependencies directly from source (TimesFM is a GitHub dependency):
```bash
git clone https://github.com/google-research/timesfm.git
pip install -e timesfm/
pip install -r requirements.txt
```

### 2. Download Base Weights
Download the Google TimesFM 500M weights locally to your environment:
```bash
python scripts/download_base_model.py
```

### 3. Training
To start finetuning the model locally or inside a distributed cloud node (e.g., dual NVIDIA T4s), run the training module:
```bash
python src/train.py --batch_size 32 --epochs 5 --learning_rate 2e-5
```

### 4. Inference and Evaluation
To forecast utilizing the resulting trained weights `cloud-pre-model/`, you can use the evaluation module:
```bash
python src/evaluate.py
```

## Community and Models
The resulting fine-tuned weights for this repository can be uploaded to Hugging Face. The objective of this repository is to act as the primary codebase tracking data preparation, custom implementation tweaks, and training recipes ensuring full transparency.
