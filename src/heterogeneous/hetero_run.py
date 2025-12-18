from src.heterogeneous.hetero_build_graph import build_hetero_graph
from src.heterogeneous.hetero_add_features import add_node_features
from src.heterogeneous.hetero_gnn_model import HeteroGNN


def main():
    data = build_hetero_graph()
    data = add_node_features(data)

    model = HeteroGNN()
    out = model(data.x_dict, data.edge_index_dict)

    print("Output embeddings:")
    for k, v in out.items():
        print(k, v.shape)


if __name__ == "__main__":
    main()
