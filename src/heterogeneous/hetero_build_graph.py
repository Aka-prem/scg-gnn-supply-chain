import torch
from torch_geometric.data import HeteroData
from src.heterogeneous.hetero_load_data import load_hetero_raw_data

def build_hetero_graph():
    plant_storage_df, product_group_df = load_hetero_raw_data()

    # 🔴 DROP INVALID ROWS (CRITICAL FIX)
    plant_storage_df = plant_storage_df.dropna(
        subset=["Node", "Plant", "Storage Location"]
    )

    data = HeteroData()

    # Node counts
    data["product"].num_nodes = plant_storage_df["Node"].nunique()
    data["plant"].num_nodes = plant_storage_df["Plant"].nunique()
    data["storage"].num_nodes = plant_storage_df["Storage Location"].nunique()

    # Index mappings
    product_map = {
        n: i for i, n in enumerate(plant_storage_df["Node"].unique())
    }
    plant_map = {
        n: i for i, n in enumerate(plant_storage_df["Plant"].unique())
    }
    storage_map = {
        n: i for i, n in enumerate(plant_storage_df["Storage Location"].unique())
    }

    # Forward edges
    product_to_plant = torch.tensor([
        [product_map[p] for p in plant_storage_df["Node"]],
        [plant_map[p] for p in plant_storage_df["Plant"]],
    ], dtype=torch.long)

    plant_to_storage = torch.tensor([
        [plant_map[p] for p in plant_storage_df["Plant"]],
        [storage_map[s] for s in plant_storage_df["Storage Location"]],
    ], dtype=torch.long)

    # Reverse edges
    plant_to_product = torch.flip(product_to_plant, [0])
    storage_to_plant = torch.flip(plant_to_storage, [0])

    # Assign edges
    data["product", "produced_at", "plant"].edge_index = product_to_plant
    data["plant", "produces", "product"].edge_index = plant_to_product

    data["plant", "ships_to", "storage"].edge_index = plant_to_storage
    data["storage", "receives_from", "plant"].edge_index = storage_to_plant

    return data


if __name__ == "__main__":
    data = build_hetero_graph()
    print(data)
