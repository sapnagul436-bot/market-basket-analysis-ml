# Market Basket Analysis

A Machine Learning project that discovers purchasing patterns and product associations in grocery transactions using **Apriori, FP-Growth, and Association Rule Mining**.

## Project Overview

Market Basket Analysis helps identify products that customers tend to purchase together. This project analyzes grocery transaction data to discover frequent itemsets, generate association rules, and identify potential product-bundling opportunities.

## Objectives

- Prepare and transform grocery transaction data into a binary basket.
- Discover frequent itemsets using Apriori and FP-Growth.
- Generate association rules using support, confidence, and lift.
- Identify positive product associations.
- Visualize purchasing patterns.
- Build an interactive Streamlit dashboard.

## Dataset

**Dataset:** Groceries Dataset

The dataset contains customer purchases recorded by member number, date, and product description.

| Attribute | Description |
|---|---|
| Member_number | Customer identifier |
| Date | Purchase date |
| itemDescription | Purchased product |

### Processed Dataset

- Original purchase records: 38,765
- Unique members: 3,898
- Transactions: 14,963
- Unique products: 167
- Missing values: 0

A transaction is defined as one member's purchases on one date. Duplicate member-date-product records are removed during preprocessing.

## Technologies Used

- Python 3.11
- Pandas and NumPy
- MLxtend
- Matplotlib
- Streamlit
- Plotly
- Scikit-learn

## Methodology

### 1. Data Preprocessing

- Loaded and cleaned grocery purchase records.
- Converted dates into datetime format.
- Standardized product names.
- Removed duplicate product entries within the same member-date transaction.
- Converted purchases into a binary transaction basket.

### 2. Frequent Itemset Mining

Two algorithms were implemented:

- **Apriori:** Finds frequent itemsets using minimum support.
- **FP-Growth:** Discovers frequent itemsets using an FP-tree.

Both algorithms identified 330 frequent itemsets with a minimum support threshold of 0.002.

### 3. Association Rule Mining

Association rules were generated using a minimum confidence threshold of 0.05.

The following measures were used:

- **Support:** Frequency of an itemset in all transactions.
- **Confidence:** Probability of purchasing the consequent when the antecedent is purchased.
- **Lift:** Strength of an association compared with what would be expected if the products were independent.

A lift greater than 1 indicates a positive association.

### 4. Product Bundle Recommendations

Positive-lift rules were extracted to identify potential product associations.

## Results

| Metric | Result |
|---|---:|
| Transactions | 14,963 |
| Unique Products | 167 |
| Apriori Itemsets | 330 |
| FP-Growth Itemsets | 330 |
| Association Rules | 219 |
| Positive-Lift Recommendations | 24 |
| Minimum Support | 0.002 |
| Minimum Confidence | 0.05 |

### Top Product Associations

| Association | Support | Confidence | Lift |
|---|---:|---:|---:|
| Curd â†’ Sausage | 0.002941 | 0.087302 | 1.446615 |
| Brown bread â†’ Canned beer | 0.002406 | 0.063943 | 1.362937 |
| Frozen vegetables â†’ Sausage | 0.002072 | 0.073986 | 1.225966 |
| Bottled beer â†’ Sausage | 0.003342 | 0.073746 | 1.222000 |

These are exploratory associations. Their relatively low support means they should not be interpreted as guaranteed sales outcomes.

## Visualizations

The project generates:

- Top 10 frequently purchased products.
- Top 10 product associations by lift.
- Support versus confidence scatter plot.

## Streamlit Dashboard

The interactive dashboard provides five sections:

1. Overview
2. Frequent Products
3. Association Rules
4. Bundle Recommendations
5. Visualizations

## Project Structure

```text
Task_05_Market_Basket_Analysis/
â”‚
â”œâ”€â”€ app/
â”‚   â””â”€â”€ app.py
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â””â”€â”€ processed/
â”‚       â””â”€â”€ transaction_basket.csv
â”‚
â”œâ”€â”€ models/
â”‚
â”œâ”€â”€ notebooks/
â”‚
â”œâ”€â”€ outputs/
â”‚   â”œâ”€â”€ apriori_itemsets.csv
â”‚   â”œâ”€â”€ fpgrowth_itemsets.csv
â”‚   â”œâ”€â”€ association_rules.csv
â”‚   â”œâ”€â”€ bundle_recommendations.csv
â”‚   â”œâ”€â”€ top_products.png
â”‚   â”œâ”€â”€ top_association_rules.png
â”‚   â””â”€â”€ support_confidence.png
â”‚
â”œâ”€â”€ reports/
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ prepare_data.py
â”‚   â”œâ”€â”€ mine_patterns.py
â”‚   â”œâ”€â”€ association_rules.py
â”‚   â”œâ”€â”€ recommend_bundles.py
â”‚   â””â”€â”€ visualize_results.py
â”‚
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_analysis.py
â”‚
â”œâ”€â”€ .gitignore
â”œâ”€â”€ requirements.txt
â””â”€â”€ README.md
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd Task_05_Market_Basket_Analysis
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the dataset at:

```text
data/raw/groceries.csv
```

## Run the Project

Run preprocessing:

```bash
python src/prepare_data.py
```

Run frequent itemset mining:

```bash
python src/mine_patterns.py
```

Generate association rules:

```bash
python src/association_rules.py
```

Generate bundle recommendations:

```bash
python src/recommend_bundles.py
```

Generate visualizations:

```bash
python src/visualize_results.py
```

Launch the dashboard:

```bash
python -m streamlit run app/app.py
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

**Test Results:** 7 automated tests passed.

## Future Improvements

- Experiment with different support and confidence thresholds.
- Improve recommendation quality using additional transaction data.
- Explore larger retail datasets.
- Add more interactive dashboard filters.
- Evaluate recommendations on new transaction data.

## Conclusion

This project demonstrates how association rule mining can reveal purchasing patterns in grocery transactions. By comparing Apriori and FP-Growth and analyzing support, confidence, and lift, the project identifies frequent itemsets and potential product associations through an interactive dashboard.

---

**Project:** Market Basket Analysis
**Category:** Machine Learning | Association Rule Mining
