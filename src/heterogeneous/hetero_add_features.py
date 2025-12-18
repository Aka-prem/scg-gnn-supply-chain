import torch
from src.heterogeneous.hetero_build_graph import build_hetero_graph


def add_node_features(data):
    # Simple 1D features (baseline)
    data["product"].x = torch.ones((data["product"].num_nodes, 1))
    data["plant"].x = torch.ones((data["plant"].num_nodes, 1))
    data["storage"].x = torch.ones((data["storage"].num_nodes, 1))
    return data


if __name__ == "__main__":
    data = build_hetero_graph()
    data = add_node_features(data)

    print("Node features added:")
    print("Product x:", data["product"].x.shape)
    print("Plant x:", data["plant"].x.shape)
    print("Storage x:", data["storage"].x.shape)
