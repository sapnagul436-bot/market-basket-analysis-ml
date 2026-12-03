from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "outputs" / "association_rules.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

rules = pd.read_csv(INPUT_FILE)

recommendations = rules[
    (rules["lift"] > 1.0)
    & (rules["support"] >= 0.002)
].copy()

recommendations = recommendations.sort_values(
    ["lift", "confidence"],
    ascending=False
)

recommendations = recommendations[
    [
        "antecedents",
        "consequents",
        "support",
        "confidence",
        "lift"
    ]
]

recommendations.to_csv(
    OUTPUT_DIR / "bundle_recommendations.csv",
    index=False
)

print("Positive association recommendations:", len(recommendations))
print("\nTop 10 bundle recommendations:")
print(recommendations.head(10).to_string(index=False))

print("\nBundle recommendations saved.")