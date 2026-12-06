"""
Analytics Report & Insights Documentation
==========================================
Creates a reproducible retail analytics example using synthetic data.

Run:
    pip install -r requirements.txt
    python analytics_report.py

All findings are calculated from generated sample data. They are not
claims about a real business.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RANDOM_SEED = 42
N_ORDERS = 1200
OUTPUT_DIR = Path("outputs")


def create_sample_data(n_orders: int = N_ORDERS) -> pd.DataFrame:
    """Generate realistic-looking synthetic retail transactions."""
    rng = np.random.default_rng(RANDOM_SEED)

    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    order_dates = rng.choice(dates, size=n_orders)

    categories = np.array(["Electronics", "Home", "Clothing", "Beauty", "Sports"])
    category = rng.choice(
        categories, size=n_orders,
        p=[0.22, 0.20, 0.24, 0.18, 0.16]
    )
    regions = np.array(["North", "South", "East", "West"])
    region = rng.choice(regions, size=n_orders)

    base_prices = {
        "Electronics": 180.0,
        "Home": 75.0,
        "Clothing": 45.0,
        "Beauty": 30.0,
        "Sports": 60.0,
    }
    unit_price = np.array([base_prices[c] for c in category])
    unit_price = unit_price * rng.lognormal(mean=0.0, sigma=0.22, size=n_orders)

    units = rng.integers(1, 8, size=n_orders)
    discount = rng.choice(
        [0.00, 0.05, 0.10, 0.15, 0.20, 0.25],
        size=n_orders,
        p=[0.18, 0.18, 0.24, 0.20, 0.14, 0.06],
    )

    gross_sales = units * unit_price
    revenue = gross_sales * (1 - discount)

    # Synthetic costs are set as a category-specific share of gross sales.
    cost_ratio = {
        "Electronics": 0.70,
        "Home": 0.58,
        "Clothing": 0.48,
        "Beauty": 0.42,
        "Sports": 0.55,
    }
    cost = np.array([cost_ratio[c] for c in category]) * gross_sales
    profit = revenue - cost

    data = pd.DataFrame({
        "order_date": pd.to_datetime(order_dates),
        "category": category,
        "region": region,
        "units_sold": units,
        "unit_price": unit_price.round(2),
        "discount_rate": discount,
        "revenue": revenue.round(2),
        "cost": cost.round(2),
        "profit": profit.round(2),
    })

    return data.sort_values("order_date").reset_index(drop=True)


def validate_and_prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Run basic quality checks and prepare analysis fields."""
    required = {
        "order_date", "category", "region", "units_sold",
        "unit_price", "discount_rate", "revenue", "cost", "profit"
    }
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    result = data.copy()
    result["order_date"] = pd.to_datetime(result["order_date"], errors="coerce")
    numeric_cols = [
        "units_sold", "unit_price", "discount_rate",
        "revenue", "cost", "profit"
    ]
    for col in numeric_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")

    result = result.dropna(subset=["order_date", "category", "region"] + numeric_cols)
    result = result.drop_duplicates()
    result["month"] = result["order_date"].dt.to_period("M").astype(str)

    if (result["units_sold"] < 0).any():
        raise ValueError("Units sold cannot be negative.")
    if not result["discount_rate"].between(0, 1).all():
        raise ValueError("Discount rate must be between 0 and 1.")

    return result


def calculate_kpis(data: pd.DataFrame) -> dict:
    """Calculate headline business performance indicators."""
    total_revenue = float(data["revenue"].sum())
    total_profit = float(data["profit"].sum())
    total_orders = int(len(data))
    total_units = int(data["units_sold"].sum())

    return {
        "Total Revenue": total_revenue,
        "Total Profit": total_profit,
        "Profit Margin": total_profit / total_revenue if total_revenue else 0.0,
        "Orders": total_orders,
        "Units Sold": total_units,
        "Average Order Value": total_revenue / total_orders if total_orders else 0.0,
        "Average Discount": float(data["discount_rate"].mean()),
    }


def create_visualizations(data: pd.DataFrame) -> dict[str, Path]:
    """Create charts for the stakeholder report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}

    monthly = data.groupby("month", as_index=False)["revenue"].sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["month"], monthly["revenue"], marker="o")
    ax.set_title("Monthly Revenue Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    paths["monthly_revenue"] = OUTPUT_DIR / "monthly_revenue.png"
    fig.savefig(paths["monthly_revenue"], dpi=160)
    plt.close(fig)

    category = data.groupby("category")["revenue"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    category.plot(kind="barh", ax=ax)
    ax.set_title("Revenue by Product Category")
    ax.set_xlabel("Revenue")
    ax.set_ylabel("Category")
    fig.tight_layout()
    paths["category_revenue"] = OUTPUT_DIR / "category_revenue.png"
    fig.savefig(paths["category_revenue"], dpi=160)
    plt.close(fig)

    regional = data.groupby("region")["profit"].sum().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    regional.plot(kind="bar", ax=ax)
    ax.set_title("Profit by Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Profit")
    fig.tight_layout()
    paths["regional_profit"] = OUTPUT_DIR / "regional_profit.png"
    fig.savefig(paths["regional_profit"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(data["discount_rate"] * 100, data["profit"], alpha=0.45)
    ax.set_title("Discount Rate vs Profit per Order")
    ax.set_xlabel("Discount (%)")
    ax.set_ylabel("Profit per Order")
    fig.tight_layout()
    paths["discount_vs_profit"] = OUTPUT_DIR / "discount_vs_profit.png"
    fig.savefig(paths["discount_vs_profit"], dpi=160)
    plt.close(fig)

    return paths


def build_insights(data: pd.DataFrame, kpis: dict) -> tuple[list[str], list[str]]:
    """Derive findings and recommendations from the analyzed data."""
    category_revenue = data.groupby("category")["revenue"].sum().sort_values(ascending=False)
    region_profit = data.groupby("region")["profit"].sum().sort_values(ascending=False)
    monthly_revenue = data.groupby("month")["revenue"].sum().sort_values(ascending=False)

    top_category = category_revenue.index[0]
    top_region = region_profit.index[0]
    best_month = monthly_revenue.index[0]

    discount_corr = data["discount_rate"].corr(data["profit"])
    corr_text = (
        f"The sample correlation between discount rate and order profit is "
        f"{discount_corr:.2f}."
        if pd.notna(discount_corr)
        else "The discount-profit correlation could not be calculated."
    )

    findings = [
        f"{top_category} is the largest revenue-generating category in this sample.",
        f"{top_region} contributes the highest total profit among the regions.",
        f"{best_month} is the strongest month by total revenue.",
        corr_text,
        f"The overall sample profit margin is {kpis['Profit Margin']:.1%}.",
    ]

    recommendations = [
        f"Review inventory and campaign planning for {top_category}, while monitoring its margin as well as revenue.",
        f"Study the sales mix and operating practices in {top_region} to identify practices that may be transferable to other regions.",
        f"Use the strongest month, {best_month}, as a starting point for investigating seasonal demand and planning future campaigns.",
        "Evaluate discounts using incremental profit, not revenue alone; test discount levels on comparable customer or product groups.",
        "Track revenue, profit, margin, average order value, and discount rate together in a recurring KPI dashboard.",
    ]
    return findings, recommendations


def write_markdown_report(data: pd.DataFrame, kpis: dict,
                          findings: list[str], recommendations: list[str]) -> Path:
    """Write a stakeholder-ready Markdown analytics report."""
    total_orders = kpis["Orders"]
    date_min = data["order_date"].min().date()
    date_max = data["order_date"].max().date()

    report = [
        "# Retail Sales Analytics Report",
        "",
        "> **Data note:** This report analyzes a synthetic dataset generated for demonstration. "
        "The findings do not describe an actual company.",
        "",
        "## Executive Summary",
        f"The sample contains **{total_orders:,} transactions** from **{date_min}** to **{date_max}**. "
        f"It generated total revenue of **${kpis['Total Revenue']:,.2f}** and total profit of "
        f"**${kpis['Total Profit']:,.2f}**, with an overall profit margin of "
        f"**{kpis['Profit Margin']:.1%}**. Average order value was "
        f"**${kpis['Average Order Value']:,.2f}**. The analysis compares performance across "
        "categories, regions, and months and reviews the relationship between discounts and profit.",
        "",
        "## KPI Snapshot",
        "| KPI | Result |",
        "|---|---:|",
        f"| Total revenue | ${kpis['Total Revenue']:,.2f} |",
        f"| Total profit | ${kpis['Total Profit']:,.2f} |",
        f"| Profit margin | {kpis['Profit Margin']:.1%} |",
        f"| Orders | {kpis['Orders']:,} |",
        f"| Units sold | {kpis['Units Sold']:,} |",
        f"| Average order value | ${kpis['Average Order Value']:,.2f} |",
        f"| Average discount | {kpis['Average Discount']:.1%} |",
        "",
        "## Key Findings",
    ]
    report.extend([f"- {item}" for item in findings])
    report += [
        "",
        "## Visualizations",
        "- `monthly_revenue.png` — monthly revenue trend.",
        "- `category_revenue.png` — revenue contribution by category.",
        "- `regional_profit.png` — total profit by region.",
        "- `discount_vs_profit.png` — order-level discount and profit relationship.",
        "",
        "## Insights and Interpretation",
        "The charts should be interpreted together rather than in isolation. A category with high revenue "
        "may not have the highest profit, and regional performance may reflect differences in category mix. "
        "The discount-profit correlation is descriptive and does not establish causation. Further testing "
        "would be required before changing pricing policy.",
        "",
        "## Actionable Recommendations",
    ]
    report.extend([f"{i}. {item}" for i, item in enumerate(recommendations, start=1)])
    report += [
        "",
        "## Method and Limitations",
        "The workflow checks required fields, converts data types, removes incomplete and duplicate rows, "
        "calculates KPIs, aggregates performance by time/category/region, and creates charts. The data is "
        "synthetic and its patterns were created for instructional purposes. These results should not be "
        "used for real commercial decisions. For a production analysis, validate source definitions, "
        "refunds, taxes, currency, costs, and data quality with business owners.",
        "",
        "## Suggested Next Steps",
        "- Validate the analysis with actual, approved business data.",
        "- Add comparisons against targets and prior periods.",
        "- Segment customers and evaluate repeat-purchase behavior.",
        "- Run controlled experiments to estimate the effect of discounts.",
        "- Publish the KPIs in a regularly refreshed dashboard.",
        "",
    ]

    path = OUTPUT_DIR / "analytics_report.md"
    path.write_text("\\n".join(report), encoding="utf-8")
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_data = create_sample_data()
    data = validate_and_prepare(raw_data)

    print("--- Data Quality Summary ---")
    print(f"Rows after validation: {len(data):,}")
    print(f"Missing values by column:\\n{data.isna().sum()}")
    print(f"Duplicate rows: {data.duplicated().sum()}")

    kpis = calculate_kpis(data)
    data.to_csv(OUTPUT_DIR / "retail_sales_data.csv", index=False)
    pd.DataFrame(
        [{"KPI": key, "Value": value} for key, value in kpis.items()]
    ).to_csv(OUTPUT_DIR / "kpi_summary.csv", index=False)

    create_visualizations(data)
    findings, recommendations = build_insights(data, kpis)
    report_path = write_markdown_report(data, kpis, findings, recommendations)

    print("\\n--- Key Performance Indicators ---")
    for key, value in kpis.items():
        if "Margin" in key or "Discount" in key:
            print(f"{key}: {value:.1%}")
        elif isinstance(value, float):
            print(f"{key}: ${value:,.2f}")
        else:
            print(f"{key}: {value:,}")

    print("\\n--- Key Findings ---")
    for finding in findings:
        print(f"- {finding}")
    print(f"\\nReport saved to: {report_path.resolve()}")
    print(f"All outputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
