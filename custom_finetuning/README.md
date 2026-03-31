# Custom Dataset Fine-Tuning Guide

This folder contains the complete workflow required to adapt the TimesFM foundational architecture to your uniquely chosen datasets. 

Whether you are predicting sales, website traffic, stock prices, or internet-of-things (IoT) metrics, the process remains structurally identical. A time-series foundation model requires a sequential numerical array to project a future numerical array.

## Step 1: Choosing a Dataset
The dataset must consist of sequential numerical instances logged at fixed intervals (e.g., hourly, daily, monthly).
We highly recommend searching platforms like Kaggle or Hugging Face Datasets for publicly available time-series logs.

Examples of compatible targets include:
- Total daily sales
- Active users per hour
- Temperature readings every minute
- Crude oil prices per day

## Step 2: Preparing the Dataset
The core mathematical requirement for TimesFM input parameters is constructing a "Sliding Window". 
The model does not accept raw CSVs directly. You must extract a 1-dimensional array representing your target variable from your CSV file.

The `dataset_preparation.py` script included in this directory demonstrates how to read a raw CSV via Pandas, filter out non-numeric columns, scale out any missing data, and convert the historical sequences into PyTorch patches suitable for distributed fine-tuning.

## Step 3: Configuring the Training Cycle
Once your data is loaded into `CloudTimeSeriesDataset`, use `custom_train_example.py`.
You will likely need to adjust the following variables according to your domain constraint:
- `freq_type`: (0=Hourly, 1=Daily, 2=Monthly/Yearly)
- `context_length`: How many past time steps the model is allowed to observe before guessing. (512 is standard).
- `horizon_length`: How many future steps the model has to forecast at once. (128 is an optimal default).

## Execution
Run the custom training pipeline natively:
```bash
python custom_train_example.py
```

The resulting model weights will overwrite the `cloud-pre-weights` and represent your specific data domain. You can push them independently to Hugging Face following the original repository structure.
