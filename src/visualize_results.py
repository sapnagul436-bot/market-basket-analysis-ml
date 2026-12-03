from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load results
itemsets = pd.read_csv(OUTPUT_DIR / "apriori_itemsets.csv")
rules = pd.read_csv(OUTPUT_DIR / "bundle_recommendations.csv")

# 1. Top 10 frequent products
single_items = itemsets[
    ~itemsets["itemsets"].str.contains(",")
].nlargest(10, "support")

plt.figure(figsize=(10, 6))
plt.barh(
    single_items["itemsets"],
    single_items["support"]
)
plt.xlabel("Support")
plt.ylabel("Product")
plt.title("Top 10 Frequently Purchased Products")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_products.png", dpi=300)
plt.close()

# 2. Top 10 association rules by lift
top_rules = rules.nlargest(10, "lift").copy()
top_rules["rule"] = (
    top_rules["antecedents"]
    + " → "
    + top_rules["consequents"]
)

plt.figure(figsize=(11, 7))
plt.barh(top_rules["rule"], top_rules["lift"])
plt.xlabel("Lift")
plt.ylabel("Association Rule")
plt.title("Top 10 Product Associations by Lift")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_association_rules.png", dpi=300)
plt.close()

# 3. Support vs Confidence
plt.figure(figsize=(9, 6))
plt.scatter(
    rules["support"],
    rules["confidence"]
)
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Association Rules: Support vs Confidence")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "support_confidence.png", dpi=300)
plt.close()

print("Visualizations created successfully:")
print("1. top_products.png")
print("2. top_association_rules.png")
print("3. support_confidence.png")