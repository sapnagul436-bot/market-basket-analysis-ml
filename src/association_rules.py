from pathlib import Path
import pandas as pd
from mlxtend.frequent_patterns import association_rules

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "transaction_basket.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

basket = pd.read_csv(INPUT_FILE, index_col=0).astype(bool)

frequent_itemsets = pd.read_csv(
    OUTPUT_DIR / "apriori_itemsets.csv"
)

frequent_itemsets["itemsets"] = frequent_itemsets["itemsets"].apply(
    lambda value: frozenset(value.split(", "))
)

rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.05
)

rules["antecedents"] = rules["antecedents"].apply(
    lambda items: ", ".join(sorted(items))
)
rules["consequents"] = rules["consequents"].apply(
    lambda items: ", ".join(sorted(items))
)

rules = rules.sort_values(
    ["lift", "confidence"],
    ascending=False
)

rules.to_csv(OUTPUT_DIR / "association_rules.csv", index=False)

print("Association rules generated:", len(rules))
print("\nTop 15 rules:")
print(
    rules[
        ["antecedents", "consequents", "support", "confidence", "lift"]
    ].head(15).to_string(index=False)
)

print("\nAssociation rule generation completed.")
