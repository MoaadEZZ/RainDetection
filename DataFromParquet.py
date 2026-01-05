import pandas as pd

df2 = pd.read_parquet("weather_filtered.parquet")
print(df2.head())
print(df2.columns)
print(len(df2))

