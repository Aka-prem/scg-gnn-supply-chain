from src.load_data import load_raw_data
from src.prepare_data import create_sliding_windows

def main():
    nodes_df, edges_df, prod_df = load_raw_data()

    series = prod_df["SOS008L02P"].values
    X, y = create_sliding_windows(series, window_size=7)

    print("Sliding window created successfully")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("First window:", X[0])
    print("First target:", y[0])

if __name__ == "__main__":
    main()
