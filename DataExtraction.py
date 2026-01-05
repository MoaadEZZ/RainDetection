"""import requests
import pandas as pd

url = "https://cckpapi.worldbank.org/api/v1/cmip6-x0.25_timeseries_tas,tasmin,hurs_timeseries_monthly_1950-2014_mean_historical_access-cm2_r1i1p1f1_mean/global_countries?_format=json"
#url = "https://cckpapi.worldbank.org/api/v1/cmip6-x0.25_timeseries_tas,sd,hurs_timeseries_annual_1950-2014,2015-2100,2015-2100.nc_mean,median,p10,p90_historical,ssp119,ssp126,ssp245,ssp370,ssp585_access-cm2_r1i1p1f1_mean/region_mna?_format=json"

response = requests.get(url)
response.raise_for_status()

data = response.json()

records = data.get("data", data)

df = pd.json_normalize(records)

df_long = df.melt(var_name="raw", value_name="value")
df_long[["variable", "country", "date"]] = df_long["raw"].str.split(".", expand=True)

df_long["date"] = pd.to_datetime(df_long["date"])
df_long = df_long.drop(columns="raw")

df_wide = (
    df_long
    .pivot_table(
        index=["country", "date"],
        columns="variable",
        values="value"
    )
    .reset_index()
)

print(df_wide.head())

df_wide.to_parquet(
    "climate_timeseries.parquet",
    index=False,
    compression="snappy"
)
print("Data saved to climate_timeseries.parquet")"""

from datasets import load_dataset

ds = load_dataset("egecandrsn/weatherdata")

columns_to_keep = [
    "name", "datetime", "tempmax", "tempmin", "temp",
    "dew", "humidity", "precip", "snow", "snowdepth",
    "windgust", "windspeed", "winddir", "cloudcover",
    "solarradiation", "conditions", "description"
]

print("Original columns:", ds["train"].column_names)

existing_columns = [
    col for col in columns_to_keep
    if col in ds["train"].column_names
]

ds_filtered = ds.remove_columns(
    [col for col in ds["train"].column_names if col not in existing_columns]
)

print("Filtered columns:", ds_filtered["train"].column_names)

df = ds_filtered["train"].to_pandas()
df.to_parquet("datasets/weather_filtered.parquet", index=False)
