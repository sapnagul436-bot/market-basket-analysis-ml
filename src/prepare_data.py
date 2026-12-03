from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "groceries.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(RAW_FILE)

df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
df["itemDescription"] = df["itemDescription"].str.strip().str.lower()

# One transaction represents one member's purchases on one date.
df = df.drop_duplicates(
    subset=["Member_number", "Date", "itemDescription"]
)

df["Transaction"] = (
    df["Member_number"].astype(str)
    + "_"
    + df["Date"].dt.strftime("%Y-%m-%d")
)

basket = (
    df.assign(purchased=1)
    .pivot_table(
        index="Transaction",
        columns="itemDescription",
        values="purchased",
        aggfunc="max",
        fill_value=0
    )
    .astype("int8")
)

output_file = OUTPUT_DIR / "transaction_basket.csv"
basket.to_csv(output_file)

print("Transaction preparation completed.")
print("Transactions:", basket.shape[0])
print("Unique products:", basket.shape[1])
print("Basket shape:", basket.shape)
print("Saved to:", output_file)
