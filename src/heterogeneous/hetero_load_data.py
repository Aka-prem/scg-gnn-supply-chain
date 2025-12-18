from pathlib import Path
import pandas as pd


def load_hetero_raw_data():
    # SCGproject root
    base_dir = Path(__file__).resolve().parents[2]

    # Correct raw data directory
    raw_dir = base_dir / "data" / "heterogeneous" / "raw"

    plant_storage_path = raw_dir / "Nodes_Edges_Plant_Storage.csv"
    product_group_path = raw_dir / "Nodes_Edges_ProductGroup_Subgroup.csv"

    print("Looking for files in:")
    print(raw_dir, "\n")

    if not plant_storage_path.exists():
        raise FileNotFoundError(f"Missing file: {plant_storage_path}")

    if not product_group_path.exists():
        raise FileNotFoundError(f"Missing file: {product_group_path}")

    plant_storage_df = pd.read_csv(plant_storage_path)
    product_group_df = pd.read_csv(product_group_path)

    print("Plant–Storage shape:", plant_storage_df.shape)
    print("ProductGroup–Subgroup shape:", product_group_df.shape)

    return plant_storage_df, product_group_df


def main():
    load_hetero_raw_data()


if __name__ == "__main__":
    main()
