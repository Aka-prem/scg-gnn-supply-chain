import os
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.heterogeneous.hetero_build_graph import build_hetero_graph
from src.heterogeneous.hetero_add_features import add_node_features
from src.heterogeneous.hetero_gnn_model import HeteroGNN


def main():
    os.makedirs("outputs", exist_ok=True)

    # Load graph
    data = build_hetero_graph()
    data = add_node_features(data)

    # Run model
    model = HeteroGNN()
    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)

    # Take plant embeddings
    plant_emb = out["plant"].cpu().numpy()

    # PCA to 2D
    pca = PCA(n_components=2)
    plant_2d = pca.fit_transform(plant_emb)

    # Plot
    plt.figure(figsize=(6, 5))
    plt.scatter(plant_2d[:, 0], plant_2d[:, 1])
    plt.title("Plant Node Embeddings (Heterogeneous GNN)")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.tight_layout()

    plt.savefig("outputs/heterogeneous/hetero_plant_embeddings.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
