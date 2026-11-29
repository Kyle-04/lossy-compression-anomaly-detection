# Lossy Time-Series Compression and Anomaly Detection

## Overview

This project investigates how lossy time-series compression affects anomaly detection performance in operational KPI telemetry.

The experiment uses 21 KPI time series from the 2018 AIOps Challenge dataset and an LSTM encoder-decoder anomaly detector. Four compression methods are evaluated:

- Piecewise Aggregate Approximation (PAA)
- Piecewise Linear Approximation (PLA)
- Discrete Cosine Transform (DCT)
- Discrete Wavelet Transform (DWT)

Each method is evaluated at 26 target compression ratios ranging from 2:1 to 100:1, resulting in 2,184 compressed experiments and 21 uncompressed baselines.

DWT demonstrated the strongest preservation of anomaly detection performance. Reconstruction fidelity alone was not a reliable predictor of detection performance.

## Running the Dashboard

The Grafana dashboard provides interactive visualizations of the experimental results, including anomaly detection performance, reconstruction error, and comparisons between compression methods.

Docker Desktop is required.

From the project root, run:

```bash
docker compose up --build -d
```

Open http://localhost:3000 in a web browser.

Default Grafana credentials:
- Username: admin
- Password: admin

MySQL, the results loader, and Grafana are configured automatically. All 2,205 experimental results are included, so no model training is required to use the dashboard.

To stop the application:

```bash
docker compose down
```

## Reproducing the Research

The original experiment used Python 3.11.18 and PyTorch with CUDA 12.8.

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the following scripts from the project root in order:

```bash
python scripts/download_kpi_dataset.py
python scripts/prepare_kpi.py
python scripts/run_kpi_baseline.py
python scripts/run_kpi_compression_experiments.py
python scripts/build_results.py
```

Existing experiment results will be reused when available. To reproduce the entire experiment, start from a clean research directory.

The original compression experiment took approximately 37 hours on an NVIDIA RTX 4080 Super, so budget your time and resources accordingly :D.

## Project Structure

- `data/` - Raw and processed KPI datasets
- `docker/` - Docker, MySQL, and Grafana configuration
- `notebooks/` - Exploratory data analysis
- `results/` - Experimental results and aggregated tables
- `scripts/` - Research execution and results processing
- `src/` - Compression algorithms and LSTM-ED implementation

Raw datasets and individual experiment outputs are excluded from Git.

## Data Source

[2018 AIOps Challenge KPI Anomaly Detection Dataset](https://github.com/NetManAIOps/KPI-Anomaly-Detection)

## Research Paper

[The Impact of Lossy Time-Series Compression on Anomaly Detection in Operational KPI Telemetry](Research_Paper.pdf)
