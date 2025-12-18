import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

from src.load_data import load_raw_data


def moving_average_forecast(series, window_size):
    preds = []
    for i in range(window_size, len(series)):
        preds.append(series[i - window_size:i].mean())
    return np.array(preds)


def main():
    os.makedirs("outputs", exist_ok=True)

    nodes_df, edges_df, prod_df = load_raw_data()

    product = "SOS008L02P"
    series = prod_df[product].values.astype(float)

    window_size = 7

    y_true = series[window_size:]
    y_pred = moving_average_forecast(series, window_size)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"Moving Average RMSE: {rmse:.2f}")

    plt.figure(figsize=(10, 4))
    plt.plot(y_true[:100], label="Actual")
    plt.plot(y_pred[:100], label="Moving Average Forecast")
    plt.legend()
    plt.title(f"Moving Average Forecast ({product})")
    plt.tight_layout()

    # ✅ SAVE FIRST
    plt.savefig("outputs/baseline_moving_average_forecast.png", dpi=300)

    # ✅ THEN SHOW
    plt.show()
    plt.close()


if __name__ == "__main__":
    main()
