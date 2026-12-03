from pathlib import Path
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "transaction_basket.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

basket = pd.read_csv(INPUT_FILE, index_col=0).astype(bool)

MIN_SUPPORT = 0.002

print("Running Apriori...")
apriori_sets = apriori(
    basket,
    min_support=MIN_SUPPORT,
    use_colnames=True
)

print("Running FP-Growth...")
fp_sets = fpgrowth(
    basket,
    min_support=MIN_SUPPORT,
    use_colnames=True
)

def format_itemsets(data):
    data = data.copy()
    data["itemsets"] = data["itemsets"].apply(
        lambda items: ", ".join(sorted(items))
    )
    return data.sort_values("support", ascending=False)

apriori_sets = format_itemsets(apriori_sets)
fp_sets = format_itemsets(fp_sets)

apriori_sets.to_csv(OUTPUT_DIR / "apriori_itemsets.csv", index=False)
fp_sets.to_csv(OUTPUT_DIR / "fpgrowth_itemsets.csv", index=False)

print("\nApriori frequent itemsets:", len(apriori_sets))
print("FP-Growth frequent itemsets:", len(fp_sets))
print("\nTop Apriori itemsets:")
print(apriori_sets.head(10).to_string(index=False))

print("\nTop FP-Growth itemsets:")
print(fp_sets.head(10).to_string(index=False))

print("\nItemset mining completed.")
