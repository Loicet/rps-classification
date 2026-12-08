# rps-classification

A Rock Paper Scissors image classification project built with TensorFlow, FastAPI, and Streamlit.

## Tech Stack

- TensorFlow — model training and inference
- FastAPI — REST API for predictions
- Streamlit — interactive web dashboard
- Pillow & NumPy — image preprocessing

## Project Structure

```
rps-classification/
├── app/
│   └── main.py        # FastAPI application
├── models/
│   └── rps_baseline_model.keras
├── dashboard.py       # Streamlit dashboard
└── requirements.txt
```

## Setup & Installation

```bash
pip install -r requirements.txt
```

## Running the App

```bash
# Start the FastAPI server
uvicorn app.main:app --reload

# Start the Streamlit dashboard
streamlit run dashboard.py
```

# Deployment Links:

1. Live Dashboard: https://rps-classification-1.onrender.com/
2. API: https://rps-classification.onrender.com/
3. API documentation: https://rps-classification.onrender.com/docs
4. Demo Video: https://youtu.be/YclYEs7mgFI?si=G_jvi5kugnXnijNF

   
### Load Testing and Scalability Evaluation

Load testing was performed using Locust to evaluate the performance of the Rock-Paper-Scissors classification API under different Docker deployment configurations.

Each test used:
- 5 concurrent users
- Spawn rate of 1 user per second
- Test duration of approximately 1 minute
- Endpoint: `POST /predict`
- Requests containing test images

#### Results

| Metric | 1 API Container | 2 API Containers | 3 API Containers |
|---|---:|---:|---:|
| Total Requests | 136 | 139 | 138 |
| Failed Requests | 0 | 0 | 0 |
| Average Response Time (ms) | 137.19 | 103.64 | 111.75 |
| Median Response Time (ms) | 100 | 100 | 110 |
| 95th Percentile (ms) | 210 | 150 | 160 |
| Maximum Response Time (ms) | 1,392 | 258 | 257 |
| Throughput (requests/sec) | 2.1 | 2.8 | 2.6 |

#### Analysis

All three configurations processed requests without failures. The two-container configuration achieved the lowest average response time (103.64 ms) and highest throughput (2.8 requests/sec).

The three-container configuration showed slightly higher average latency than the two-container configuration. This demonstrates that adding replicas does not always result in proportional performance improvements, particularly under relatively light workloads and limited hardware resources.

Overall, the experiments demonstrate successful Docker-based horizontal scaling and load balancing through Nginx.
