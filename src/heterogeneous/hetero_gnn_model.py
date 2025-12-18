import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv

class HeteroGNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = HeteroConv({
            ("product", "produced_at", "plant"): SAGEConv((1, 1), 16),
            ("plant", "produuces", "product"): SAGEConv((1, 1), 16),

            ("plant", "ships_to", "storage"): SAGEConv((1, 1), 16),
            ("storage", "receives_from", "plant"): SAGEConv((1, 1), 16),
        }, aggr="sum")

    def forward(self, x_dict, edge_index_dict):
        return self.conv1(x_dict, edge_index_dict)
