from src.load_data import load_raw_data, build_graph

# Step 1: Load CSVs
nodes_df, edges_df, prod_df = load_raw_data()

# Step 2: Build graph
graph = build_graph(nodes_df, edges_df)

# from src.model import GCNEncoder

# print("\nTraining GCN to learn node embeddings...")

# model = GCNEncoder(in_channels=1, hidden_channels=32, out_channels=16)
# optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# x = data.x
# edge_index = data.edge_index

# for epoch in range(200):
#     model.train()
#     optimizer.zero_grad()

#     z = model(x, edge_index)      # embeddings
#     loss = (z @ z.t()).mean()     # dummy contrastive loss (simple baseline)
#     loss.backward()
#     optimizer.step()

#     if epoch % 50 == 0:
#         print(f"Epoch {epoch}, Loss = {loss.item():.4f}")

# print("\nTraining complete.")
# print("Node embeddings shape:", z.shape)
# print(z[:5])  # preview first 5 products


from src.model import GCNEncoder

import torch
import torch.nn.functional as F

print("\nTraining GCN to learn node embeddings...")

model = GCNEncoder(in_channels=1, hidden_channels=32, out_channels=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

x = graph.x
edge_index = graph.edge_index

for epoch in range(200):
    model.train()
    optimizer.zero_grad()

    z = model(x, edge_index)

    # Simple self-supervised loss: embeddings should not collapse
    loss = (z @ z.t()).mean()

    loss.backward()
    optimizer.step()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss = {loss.item():.4f}")

print("\nTraining complete.")
print("Node embeddings shape:", z.shape)
print(z[:5])
