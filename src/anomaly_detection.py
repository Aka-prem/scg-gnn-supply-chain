import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import mean_squared_error

from src.load_data import load_raw_data
from src.prepare_data import create_sliding_windows


# -------------------------------
# Simple GNN-like Forecaster (MLP on windows)
# -------------------------------
class ForecastNet(nn.Module):
    def __init__(self, window_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


def main():
    os.makedirs("outputs", exist_ok=True)

    # Load data
    nodes_df, edges_df, prod_df = load_raw_data()

    product = "SOS008L02P"
    series = prod_df[product].values.astype(float)

    window_size = 7
    X, y = create_sliding_windows(series, window_size)

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).view(-1, 1)

    # Train model
    model = ForecastNet(window_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for epoch in range(200):
        optimizer.zero_grad()
        preds = model(X)
        loss = loss_fn(preds, y)
        loss.backward()
        optimizer.step()

    # Predictions
    with torch.no_grad():
        y_pred = model(X).numpy().flatten()

    y_true = y.numpy().flatten()
    residuals = np.abs(y_true - y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"GNN Forecast RMSE: {rmse:.2f}")

    # -------------------------------
    # Anomaly Detection
    # -------------------------------
    threshold = residuals.mean() + 2 * residuals.std()
    anomalies = residuals > threshold

    print(f"Detected anomalies: {anomalies.sum()}")

    # -------------------------------
    # Visualization
    # -------------------------------
    plt.figure(figsize=(12, 4))
    plt.plot(y_true[:120], label="Actual")
    plt.plot(y_pred[:120], label="Prediction")

    anomaly_idx = np.where(anomalies[:120])[0]
    plt.scatter(
        anomaly_idx,
        y_true[anomaly_idx],
        color="red",
        label="Anomaly",
        zorder=3
    )

    plt.legend()
    plt.title("GNN-Based Anomaly Detection (Production)")
    plt.tight_layout()

    plt.savefig("outputs/gnn_anomaly_detection.png", dpi=300)
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()
