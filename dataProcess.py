import sqlite3
import pandas as pd
from matplotlib import pyplot as plt
import numpy as np

db_path = "kalshi-starter-code-python/data/weather_markets.db"   # or .db
table = "trades"

markets = {}

with sqlite3.connect(db_path) as conn:
    df = pd.read_sql_query(f"SELECT * FROM {table} order by created_time", conn)

# df["no_price"]  = df["no_price"].astype("int64")
# df["yes_price"] = df["yes_price"].astype("int64")
# df["bprice"] = df["no_price"] + df["yes_price"]
# print(df["bprice"].unique())
# everything perfectly sums so will only keep yes
df = df.drop(columns=["no_price"])

features = ["taker_side","yes_price","count","tod_sin","tod_cos"]

df["before_2nd_dash"] = df["ticker"].str.split("-", n=2).str[:2].str.join("-")
num_cols = ["yes_price", "count"]
df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")
df["created_time"] = pd.to_datetime(df["created_time"], utc=True, errors="coerce")
df["created_time"] = (df["created_time"].dt.hour * 3600 + df["created_time"].dt.minute * 60 + df["created_time"].dt.second).astype("float32")/86400
df["tod_sin"] = np.sin(2*np.pi * df["created_time"]).astype("float32")
df["tod_cos"] = np.cos(2*np.pi * df["created_time"]).astype("float32")
df = df.drop(columns=["created_time"])

df["yes_price"] = df["yes_price"].astype("float32")/10000
df["count"]     = np.log1p(df["count"].astype("float32"))/13
df["taker_side"] = df["taker_side"].map({"no": 0, "yes": 1}).astype("float32")

stats = pd.DataFrame({
    "dtype": df[features].dtypes.astype(str),
    "missing": df[features].isna().sum(),
    "missing_%": (df[features].isna().mean() * 100).round(2),
    "min": df[features].min(),
    "p01": df[features].quantile(0.01),
    "p05": df[features].quantile(0.05),
    "median": df[features].median(),
    "mean": df[features].mean(),
    "std": df[features].std(),
    "p95": df[features].quantile(0.95),
    "p99": df[features].quantile(0.99),
    "max": df[features].max(),
    "skew": df[features].skew(),
    "kurt": df[features].kurt(),
}).sort_values("skew", ascending=False)

print(stats)

print("max:")
print(df["tod_sin"].max())
print(df["tod_cos"].max())
print(df["yes_price"].max())
print(df["count"].max())
print(df["taker_side"].max())
print("min:")
print(df["tod_sin"].min())
print(df["tod_cos"].min())
print(df["yes_price"].min())
print(df["count"].min())
print(df["taker_side"].min())




df["ticker_num"] = df["ticker"].str.rsplit("-", n=1).str[-1].str.replace(r"^[BT]", "", regex=True).astype(float)

print(df.head())
for data in df["before_2nd_dash"].unique():
    markets[data] = []
    i=0
    for num in sorted(df[df["before_2nd_dash"]==data]["ticker_num"].unique()):
        i+=1
        markets[data].append([num])
    while i < 6:
        markets[data].append([0.0])
        i+=1

def extend(lis,pos, item):
    # if np.array_equal(lis[pos][0],lis[pos][-1]):
    #     for i in range(6):
    #         if i == pos:
    #             lis[i] = [lis[i][0],item]
    #         else:
    #             lis[i] = [lis[i][0],lis[i][-1]]
    #print(lis)
    for i in range(6):
        if i == pos:
            lis[i].append(item)
        else:
            if np.array_equal(lis[i][0],lis[i][-1]):
                lis[i].append(np.array([0.0 for _ in features]))
            else:
                lis[i].append(lis[i][-1])
    return lis
p=0
for _, data in df.iterrows():
    for i in range(6):
        if markets[data["before_2nd_dash"]][i][0] == data["ticker_num"]:
            markets[data["before_2nd_dash"]] = extend(markets[data["before_2nd_dash"]], i, data[features].to_numpy().astype("float32"))
            break
    p+=1
    #if p > 10:
    #    break


for data in df["before_2nd_dash"].unique():
    for i in range(6):
        markets[data][i] = markets[data][i][1:]
    markets[data] = np.array(markets[data]).astype("float32").transpose(1,0,2).reshape(-1,30)
    print(markets[data].shape)
np.savez_compressed("markets_by_event.npz", **markets)
