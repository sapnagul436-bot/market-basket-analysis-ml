
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
    layout="wide"
)

# Load project results
@st.cache_data
def load_data():
    basket = pd.read_csv(
        DATA_DIR / "transaction_basket.csv",
        index_col=0
    )

    itemsets = pd.read_csv(
        OUTPUT_DIR / "apriori_itemsets.csv"
    )

    rules = pd.read_csv(
        OUTPUT_DIR / "association_rules.csv"
    )

    recommendations = pd.read_csv(
        OUTPUT_DIR / "bundle_recommendations.csv"
    )

    return basket, itemsets, rules, recommendations


basket, itemsets, rules, recommendations = load_data()

# Sidebar
st.sidebar.title("🛒 Market Basket Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Frequent Products",
        "Association Rules",
        "Bundle Recommendations",
        "Visualizations"
    ]
)

st.title("Market Basket Analysis Dashboard")
st.caption(
    "Discover frequently purchased products and meaningful "
    "product associations using Apriori and FP-Growth."
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Transactions", f"{basket.shape[0]:,}")
    col2.metric("Unique Products", f"{basket.shape[1]:,}")
    col3.metric("Frequent Itemsets", f"{len(itemsets):,}")
    col4.metric("Association Rules", f"{len(rules):,}")

    st.subheader("Dataset Information")

    st.write(
        "This project analyzes grocery purchases to identify "
        "products that frequently occur together in customer baskets."
    )

    st.write(
        "A transaction represents one member's purchases "
        "on a particular date."
    )

    st.subheader("Algorithms Used")

    st.markdown("""
    - **Apriori:** Identifies frequent product combinations.
    - **FP-Growth:** Finds frequent itemsets using an FP-tree.
    - **Association Rules:** Measures relationships using support,
      confidence, and lift.
    """)

    st.subheader("Mining Configuration")

    st.write("Minimum Support: 0.002")
    st.write("Minimum Confidence: 0.05")

    st.info(
        "Positive associations have lift greater than 1. "
        "These indicate products purchased together more often "
        "than expected under independence."
    )


# --------------------------------------------------
# FREQUENT PRODUCTS
# --------------------------------------------------

elif page == "Frequent Products":

    st.header("Frequently Purchased Products")

    single_items = itemsets[
        ~itemsets["itemsets"].str.contains(",", regex=False)
    ].sort_values("support", ascending=False)

    st.subheader("Top 20 Products")

    top_products = single_items.head(20)

    st.bar_chart(
        top_products.set_index("itemsets")["support"],
        horizontal=True
    )

    st.subheader("Frequent Itemsets")

    st.dataframe(
        itemsets.sort_values("support", ascending=False),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# ASSOCIATION RULES
# --------------------------------------------------

elif page == "Association Rules":

    st.header("Association Rules")

    min_lift = st.slider(
        "Minimum Lift",
        min_value=0.0,
        max_value=2.0,
        value=1.0,
        step=0.05
    )

    min_confidence = st.slider(
        "Minimum Confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.05,
        step=0.01
    )

    filtered_rules = rules[
        (rules["lift"] >= min_lift)
        & (rules["confidence"] >= min_confidence)
    ]

    st.metric("Matching Rules", len(filtered_rules))

    st.dataframe(
        filtered_rules[
            [
                "antecedents",
                "consequents",
                "support",
                "confidence",
                "lift"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# BUNDLE RECOMMENDATIONS
# --------------------------------------------------

elif page == "Bundle Recommendations":

    st.header("Product Bundle Recommendations")

    st.write(
        "Explore product associations with positive lift."
    )

    st.caption(
        "These are exploratory associations, not guaranteed "
        "sales or bundle-performance predictions."
    )

    if recommendations.empty:
        st.warning("No positive associations were found.")
    else:
        st.dataframe(
            recommendations,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Explore a Product")

        products = sorted(
            recommendations["antecedents"].unique()
        )

        selected_product = st.selectbox(
            "Select a product",
            products
        )

        product_rules = recommendations[
            recommendations["antecedents"] == selected_product
        ]

        st.write("Suggested associated products:")

        st.dataframe(
            product_rules[
                ["consequents", "support", "confidence", "lift"]
            ],
            use_container_width=True,
            hide_index=True
        )


# --------------------------------------------------
# VISUALIZATIONS
# --------------------------------------------------

elif page == "Visualizations":

    st.header("Analysis Visualizations")

    chart_files = [
        (
            "Top Frequently Purchased Products",
            "top_products.png"
        ),
        (
            "Top Product Associations by Lift",
            "top_association_rules.png"
        ),
        (
            "Support vs Confidence",
            "support_confidence.png"
        )
    ]

    for title, filename in chart_files:
        st.subheader(title)

        image_path = OUTPUT_DIR / filename

        if image_path.exists():
            st.image(str(image_path), use_container_width=True)
        else:
            st.warning(f"Visualization not found: {filename}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Market Basket Analysis | ML Internship")
