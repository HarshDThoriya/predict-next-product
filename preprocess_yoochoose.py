import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "yoochoose-clicks.dat"
OUT_PATH = DATA_DIR / "sessions.csv"

# Use more data for better training. Set to None for full file if RAM allows.
N_ROWS = 1_000_000  # or None

print(f"Reading from: {RAW_PATH.resolve()}")
print(f"Loading {RAW_PATH} (nrows={N_ROWS})...")

# File is comma-separated: session_id,timestamp,item_id,category
df = pd.read_csv(
    RAW_PATH,
    header=None,
    names=["session_id", "timestamp", "item_id", "category"],
    sep=",",
    nrows=N_ROWS
)

print("\nAfter initial read:")
print("df.shape =", df.shape)
print(df.head(5))
print(df.dtypes)

# Keep only needed columns
df = df[["session_id", "item_id", "timestamp"]]
print("\nAfter selecting columns (session_id, item_id, timestamp):")
print("df.shape =", df.shape)
print(df.head(5))

# Check how many NAs we have before dropping them
print("\nNull counts before dropna:")
print(df.isna().sum())

# Drop rows with missing values
df.dropna(subset=["session_id", "item_id", "timestamp"], inplace=True)

print("\nAfter dropna:")
print("df.shape =", df.shape)
print(df.head(5))

# Sort by (session_id, timestamp)
df.sort_values(["session_id", "timestamp"], inplace=True)

print("\nAfter sort:")
print("df.shape =", df.shape)
print(df.head(5))

# Save to CSV
OUT_PATH.parent.mkdir(exist_ok=True)
df.to_csv(OUT_PATH, index=False)
print(f"\nWrote cleaned sessions to {OUT_PATH}")
