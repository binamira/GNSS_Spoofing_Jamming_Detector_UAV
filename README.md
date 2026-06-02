# UAV GNSS Spoofing and Jamming Detection

Graduation project — real-time GNSS attack detection for UAVs using 
machine learning on PX4 EKF2 estimator innovations.

## Models
- XGBoost (primary)
- LSTM
- TCN

## Dataset
UAV Attack Dataset — Whelan et al., IEEE DataPort
https://dx.doi.org/10.21227/00dg-0d12

## Setup
pip install -r requirements.txt

## Pipeline
loader → merger → engineer → windower → splitter → scaler → model