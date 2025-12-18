import pandas as pd
import torch
from torch_geometric.data import Data

# ========== FILE PATHS (Windows SAFE) ==========

nodes_path = r"C:\Users\katta\OneDrive\Desktop\SCGproject\SCG-main\raw\homogeneous\Nodes\Nodes.csv"
edges_path = r"C:\Users\katta\OneDrive\Desktop\SCGproject\SCG-main\raw\homogeneous\Edges\Edges (Plant).csv"
production_path = production_path = r"C:\Users\katta\OneDrive\Desktop\SCGproject\SCG-main\raw\homogeneous\Temporal Data\Unit\Production .csv"


def load_raw_data():
    print("Loading CSV files...")

    df_nodes = pd.read_csv(nodes_path)
    df_edges = pd.read_csv(edges_path)
    df_prod = pd.read_csv(production_path)

    print("Nodes shape:", df_nodes.shape)
    print(df_nodes.head())

    print("\nEdges shape:", df_edges.shape)
    print(df_edges.head())

    print("\nProduction shape:", df_prod.shape)
    print(df_prod.head())

    return df_nodes, df_edges, df_prod


def build_graph(df_nodes, df_edges):
    print("\nBuilding PyG Graph...")

    # Node indexing — convert node names to numeric IDs
    node_col = df_nodes.columns[0]
    df_nodes['node_id'] = df_nodes[node_col].astype('category').cat.codes

    num_nodes = df_nodes['node_id'].nunique()

    # Edge indexing
    src_col = df_edges.columns[0]
    dst_col = df_edges.columns[1]

    df_edges['src'] = df_edges[src_col].astype('category').cat.codes
    df_edges['dst'] = df_edges[dst_col].astype('category').cat.codes

    # Create edge_index
    edge_index = torch.tensor(df_edges[['src','dst']].values.T, dtype=torch.long)

    # Create dummy node features: 1 per node
    x = torch.ones((num_nodes, 1), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)

    print("\nGraph object:")
    print(data)

    return data
