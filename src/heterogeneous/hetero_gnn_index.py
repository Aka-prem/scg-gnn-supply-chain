import pandas as pd

df_ps = pd.read_csv("raw/heterogeneous/Nodes and Edges (Plant & Storage).csv")
df_pg = pd.read_csv("raw/heterogeneous/Nodes and Edges (Product Group and Subgroup).csv")

print(df_ps.head())
print(df_ps.columns)

print(df_pg.head())
print(df_pg.columns)
