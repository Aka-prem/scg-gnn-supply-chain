import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from src.load_data import load_raw_data


def create_sliding_windows(series, window_size=7):
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i:i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)


def main():
    # Load data
    nodes_df, edges_df, prod_df = load_raw_data()

    # Choose ONE product (homogeneous product)
    product = "SOS008L02P"
    series = prod_df[product].values

    # Sliding window
    window_size = 7
    X, y = create_sliding_windows(series, window_size)

    # Train-test split (80-20)
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Linear Regression baseline
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"Baseline Linear Regression RMSE: {rmse:.2f}")

    # Visualization
    plt.figure(figsize=(10, 4))
    plt.plot(y_test, label="Actual")
    plt.plot(y_pred, label="Predicted")
    plt.title(f"Baseline Forecast for {product}")
    plt.xlabel("Time")
    plt.ylabel("Production")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/baseline_lr_forecast.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
