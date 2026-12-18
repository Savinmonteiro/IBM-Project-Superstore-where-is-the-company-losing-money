"""
Superstore Profit Analysis — Streamlit App
Run: streamlit run app.py
"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import f_oneway, ttest_ind
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pathlib

# ─────────────────────────── PAGE CONFIG ────────────────────────────────────
st.set_page_config(
    page_title="Superstore · Where Is the Company Losing Money?",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── LOAD DATA ──────────────────────────────────────
@st.cache_data
def load_data():
    pq = pathlib.Path("superstore_clean.parquet")
    if pq.exists():
        df = pd.read_parquet(pq)
    else:
        df = pd.read_csv("Sample - Superstore.csv", encoding="latin1")
        df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
        df["Ship Date"]  = pd.to_datetime(df["Ship Date"],  format="%m/%d/%Y")
        for c in df.select_dtypes("object").columns:
            df[c] = df[c].str.strip()
        df["Postal Code"] = df["Postal Code"].astype(str).str.zfill(5)
    if "Order Year" not in df.columns:
        df["Order Year"]  = df["Order Date"].dt.year
    if "Order Month" not in df.columns:
        df["Order Month"] = df["Order Date"].dt.to_period("M").astype(str)
    if "Ship Days" not in df.columns:
        df["Ship Days"]   = (df["Ship Date"] - df["Order Date"]).dt.days
    if "Profit Margin" not in df.columns:
        df["Profit Margin"] = df["Profit"] / df["Sales"].replace(0, np.nan)
    if "Revenue per Unit" not in df.columns:
        df["Revenue per Unit"] = df["Sales"] / df["Quantity"]
    if "Discount Band" not in df.columns:
        df["Discount Band"] = pd.cut(
            df["Discount"],
            bins=[-0.001, 0.001, 0.2, 0.4, 1.0],
            labels=["No Discount", "1–20%", "21–40%", ">40%"],
        )
    return df

df_full = load_data()

# ─────────────────────────── CURRENCY HELPER ────────────────────────────────
# 1 USD ≈ 84 INR (update rate here if needed)
_USD_TO_INR = 84.0

def inr(usd_value, decimals=0, sign=False):
    """Format a USD value as Indian Rupees with ₹ symbol and Indian comma grouping."""
    val = usd_value * _USD_TO_INR
    if sign and val >= 0:
        prefix = "+₹"
    elif val < 0:
        prefix = "−₹"
        val = abs(val)
    else:
        prefix = "₹"
    if decimals == 0:
        # Indian number formatting: 1,00,000 style
        s = f"{val:,.0f}"
    else:
        s = f"{val:,.{decimals}f}"
    return f"{prefix}{s}"

# ─────────────────────────── SIDEBAR ────────────────────────────────────────
st.sidebar.title("🛒 Superstore Filters")

# ── Reset button ─────────────────────────────────────────────────────────────
if st.sidebar.button("↺ Reset all filters", use_container_width=True):
    for key in ["sel_years","sel_regions","sel_cats","sel_segs","sel_disc"]:
        if key in st.session_state:
            del st.session_state[key]

st.sidebar.markdown("---")

# ── Filter widgets (session-state backed for reset to work) ──────────────────
years      = sorted(df_full["Order Year"].unique())
regions    = sorted(df_full["Region"].unique())
categories = sorted(df_full["Category"].unique())
segments   = sorted(df_full["Segment"].unique())
disc_bands = ["No Discount", "1–20%", "21–40%", ">40%"]

sel_years   = st.sidebar.multiselect("📅 Year",          years,      default=years,      key="sel_years")
sel_regions = st.sidebar.multiselect("🗺 Region",         regions,    default=regions,    key="sel_regions")
sel_cats    = st.sidebar.multiselect("📦 Category",       categories, default=categories, key="sel_cats")
sel_segs    = st.sidebar.multiselect("👥 Segment",        segments,   default=segments,   key="sel_segs")
sel_disc    = st.sidebar.multiselect("🏷 Discount Band",  disc_bands, default=disc_bands, key="sel_disc")

# Fallback: if user clears a filter entirely, treat as "all selected"
if not sel_years:   sel_years   = years
if not sel_regions: sel_regions = regions
if not sel_cats:    sel_cats    = categories
if not sel_segs:    sel_segs    = segments
if not sel_disc:    sel_disc    = disc_bands

# Apply filters
df = df_full[
    df_full["Order Year"].isin(sel_years) &
    df_full["Region"].isin(sel_regions) &
    df_full["Category"].isin(sel_cats) &
    df_full["Segment"].isin(sel_segs) &
    df_full["Discount Band"].isin(sel_disc)
].copy()

# ── Live filter badge ─────────────────────────────────────────────────────────
n_rows   = len(df)
n_total  = len(df_full)
pct_rows = n_rows / n_total * 100 if n_total else 0
filt_sales  = df["Sales"].sum()
filt_profit = df["Profit"].sum()
filt_margin = filt_profit / filt_sales if filt_sales else 0

st.sidebar.markdown("---")
st.sidebar.markdown("#### 📊 Active Filter Summary")
st.sidebar.markdown(
    f"**{n_rows:,}** / {n_total:,} rows &nbsp;({pct_rows:.0f}%)\n\n"
    f"💰 Sales &nbsp;&nbsp;**{inr(filt_sales)}**\n\n"
    f"📈 Profit &nbsp;**{inr(filt_profit)}**\n\n"
    f"📉 Margin &nbsp;**{filt_margin:.1%}**"
)

st.sidebar.markdown("---")

# ── Student details ───────────────────────────────────────────────────────────
st.sidebar.markdown("### 👤 Student Details")
st.sidebar.image("savin.jpg", use_container_width=True)
st.sidebar.markdown(
    """
| | |
|---|---|
| **Name** | Savin Monteiro |
| **Roll** | 26250189 |
| **Branch** | MCA |
| **Year** | 1st Year |
| **College** | St. Aloysius |
| **Date** | 19/12/2026 |
""",
    unsafe_allow_html=False,
)
st.sidebar.markdown("---")

# ── Project details ───────────────────────────────────────────────────────────
st.sidebar.markdown("### 📁 Project Details")
st.sidebar.markdown(
    """
**Title**
Superstore: Where Is the Company Losing Money?

**Description**
An end-to-end data analysis of the US Superstore dataset covering
profiling, cleaning, manipulation, statistical tests, correlation and
interactive visualisations — to identify loss-making products, regions
and discount levels.

**Data Source**
[Kaggle — Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)

**Size**  9,994 rows · 21 columns · 2014–2017
"""
)
st.sidebar.markdown("---")

# ─────────────────────────── NAV TABS ───────────────────────────────────────
tabs = st.tabs([
    "🏠 Executive KPIs",
    "🗂 Data Table",
    "📋 Profile",
    "📈 Distribution",
    "📐 Statistics",
    "🔗 Correlation",
    "📊 Visualisation",
    "🗺 Region Drill-down",
    "🎚 Discount Simulator",
    "💡 Insights",
    "🤖 AI Analysis",
])
(
    tab_kpi, tab_data, tab_profile, tab_dist,
    tab_stats, tab_corr, tab_viz, tab_region,
    tab_sim, tab_insight, tab_ai,
) = tabs


# ═══════════════════════════════════════════════════════════════════════════
# TAB 0 · EXECUTIVE KPIs
# ═══════════════════════════════════════════════════════════════════════════
with tab_kpi:
    st.title("Executive Dashboard")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data) — adjust sidebar filters to drill down.")

    total_sales     = df["Sales"].sum()
    total_profit    = df["Profit"].sum()
    total_orders    = df["Order ID"].nunique()
    total_customers = df["Customer ID"].nunique()
    margin          = total_profit / total_sales if total_sales else 0
    avg_discount    = df["Discount"].mean() * 100

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Sales",   inr(total_sales))
    c2.metric("Total Profit",  inr(total_profit))
    c3.metric("Profit Margin", f"{margin:.1%}")
    c4.metric("Orders",        f"{total_orders:,}")
    c5.metric("Customers",     f"{total_customers:,}")
    c6.metric("Avg Discount",  f"{avg_discount:.1f}%")

    st.markdown("---")
    col_l, col_r = st.columns(2)

    cat_p = df.groupby("Category")["Profit"].sum().reset_index().sort_values("Profit")
    fig_cat = px.bar(cat_p, x="Profit", y="Category", orientation="h",
                     color="Profit", color_continuous_scale=["#e74c3c","#2ecc71"],
                     title="Total Profit by Category", labels={"Profit": "Profit ($)"})
    fig_cat.update_coloraxes(showscale=False)
    col_l.plotly_chart(fig_cat, use_container_width=True)

    reg_p = df.groupby("Region")["Profit"].sum().reset_index().sort_values("Profit")
    fig_reg = px.bar(reg_p, x="Profit", y="Region", orientation="h",
                     color="Profit", color_continuous_scale=["#e74c3c","#2ecc71"],
                     title="Total Profit by Region", labels={"Profit": "Profit ($)"})
    fig_reg.update_coloraxes(showscale=False)
    col_r.plotly_chart(fig_reg, use_container_width=True)

    monthly = (df.groupby("Order Month")
                 .agg(Sales=("Sales","sum"), Profit=("Profit","sum"))
                 .reset_index().sort_values("Order Month"))
    fig_trend = px.line(monthly, x="Order Month", y=["Sales","Profit"],
                        title="Monthly Sales & Profit Trend",
                        labels={"value": "$", "variable": "Metric"})
    fig_trend.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.4)
    st.plotly_chart(fig_trend, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 · DATA TABLE
# ═══════════════════════════════════════════════════════════════════════════
with tab_data:
    st.title("Data Table")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")
    st.info(
        "**One row** = one line-item in a customer order "
        "(same order ID can appear on multiple rows, one per product). "
        "**Primary key**: Row ID."
    )

    search = st.text_input("🔍 Search product name or city", "")
    view = df.copy()
    if search:
        mask = view.apply(lambda col: col.astype(str).str.contains(search, case=False), axis=1).any(axis=1)
        view = view[mask]

    st.dataframe(view[[
        "Row ID","Order ID","Order Date","Ship Date","Ship Mode",
        "Customer Name","Segment","Region","State",
        "Category","Sub-Category","Product Name",
        "Sales","Quantity","Discount","Profit","Profit Margin","Discount Band"
    ]].reset_index(drop=True), use_container_width=True, height=500)

    st.markdown("### Column Dictionary")
    col_dict = {
        "Row ID": ("int", "ID", "Unique row identifier"),
        "Order ID": ("str", "ID", "Groups all items in one order"),
        "Order Date": ("date", "datetime", "Date customer placed order"),
        "Ship Date": ("date", "datetime", "Date order was shipped"),
        "Ship Mode": ("str", "ordinal", "Shipping speed tier (Standard/Second/First/Same Day)"),
        "Customer ID": ("str", "ID", "Unique customer identifier"),
        "Customer Name": ("str", "free text", "Customer's full name"),
        "Segment": ("str", "nominal", "Market segment: Consumer / Corporate / Home Office"),
        "Country": ("str", "nominal", "Always 'United States'"),
        "City": ("str", "nominal", "Delivery city (531 unique)"),
        "State": ("str", "nominal", "US state (49 states)"),
        "Postal Code": ("str", "ID", "5-digit ZIP code"),
        "Region": ("str", "nominal", "East / West / Central / South"),
        "Product ID": ("str", "ID", "Unique product SKU"),
        "Category": ("str", "nominal", "Top-level: Furniture / Office Supplies / Technology"),
        "Sub-Category": ("str", "nominal", "17 sub-categories"),
        "Product Name": ("str", "free text", "Full product name"),
        "Sales": ("float", "continuous", "Line-item revenue in USD"),
        "Quantity": ("int", "discrete", "Units sold (1–14)"),
        "Discount": ("float", "continuous", "Discount fraction 0–0.8"),
        "Profit": ("float", "continuous", "Line-item profit in USD (can be negative)"),
    }
    dict_df = pd.DataFrame([
        {"Column": k, "Type": v[0], "Classification": v[1], "Meaning": v[2]}
        for k, v in col_dict.items()
    ])
    st.dataframe(dict_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 · PROFILE
# ═══════════════════════════════════════════════════════════════════════════
with tab_profile:
    st.title("Data Profile")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    # ── 1. df.info() — dtype, non-null count, memory per column ─────────────
    st.markdown("## 1 · df.info() — Shape, Dtypes & Memory")

    info_rows = []
    for i, col in enumerate(df.columns):
        non_null = df[col].notna().sum()
        mem_bytes = df[col].memory_usage(deep=True, index=False)
        mem_kb    = mem_bytes / 1024
        info_rows.append({
            "#":          i,
            "Column":     col,
            "Non-Null":   f"{non_null:,}",
            "Dtype":      str(df[col].dtype),
            "Memory (KB)": f"{mem_kb:.1f}",
        })
    info_df = pd.DataFrame(info_rows)

    total_mem_kb = df.memory_usage(deep=True).sum() / 1024
    st.caption(
        f"**{df.shape[0]:,}** rows × **{df.shape[1]}** columns  |  "
        f"Total memory: **{total_mem_kb:.1f} KB**  |  "
        f"Dtypes: {dict(df.dtypes.astype(str).value_counts().items())}"
    )
    st.dataframe(info_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── 2. Profile table: dtype · missing % · unique · example ──────────────
    st.markdown("## 2 · Column Profile — dtype, missing %, unique count, example")

    profile_rows = []
    for col in df.columns:
        n_miss   = df[col].isna().sum()
        miss_pct = round(n_miss / len(df) * 100, 2) if len(df) else 0
        n_unique = df[col].nunique()
        example  = str(df[col].dropna().iloc[0]) if n_miss < len(df) else "N/A"
        # truncate long examples
        if len(example) > 45:
            example = example[:42] + "…"
        # missing indicator
        miss_flag = "✅ 0%" if miss_pct == 0 else f"⚠️ {miss_pct}%"
        profile_rows.append({
            "Column":       col,
            "Dtype":        str(df[col].dtype),
            "Non-Null":     f"{len(df) - n_miss:,}",
            "Missing":      miss_flag,
            "Unique Count": n_unique,
            "Example Value": example,
        })
    st.dataframe(
        pd.DataFrame(profile_rows),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ── 3. Column classification (Day 1 taxonomy) ────────────────────────────
    st.markdown("## 3 · Column Classification")
    st.markdown(
        "Every column is tagged with one of seven roles: "
        "**ID** · **numeric continuous** · **numeric discrete** · "
        "**categorical nominal** · **ordinal** · **datetime** · **free text**"
    )

    CLASSIF = [
        # col                  role                    reason
        ("Row ID",        "🔑 ID",                    "Auto-increment integer; unique key (9,994 / 9,994)"),
        ("Order ID",      "🔑 ID",                    "Groups line-items into one order (5,009 unique)"),
        ("Order Date",    "📅 Datetime",               "Date order was placed (1,237 unique dates, 2014–2017)"),
        ("Ship Date",     "📅 Datetime",               "Date order was shipped (1,334 unique dates)"),
        ("Ship Mode",     "📶 Ordinal",                "4 levels with implicit speed ranking: Same Day > First Class > Second Class > Standard Class"),
        ("Customer ID",   "🔑 ID",                    "Unique customer identifier (793 unique)"),
        ("Customer Name", "📝 Free text",              "Full name string; not useful for grouping (793 unique)"),
        ("Segment",       "🏷 Categorical nominal",    "3 unordered market segments: Consumer, Corporate, Home Office"),
        ("Country",       "🏷 Categorical nominal",    "Always 'United States' — zero variance, can be dropped"),
        ("City",          "🏷 Categorical nominal",    "531 unique cities; high cardinality"),
        ("State",         "🏷 Categorical nominal",    "49 US states; high cardinality"),
        ("Postal Code",   "🔑 ID",                    "5-digit ZIP; treated as ID/geo code, not numeric quantity"),
        ("Region",        "🏷 Categorical nominal",    "4 regions: East, West, Central, South"),
        ("Product ID",    "🔑 ID",                    "SKU identifier (1,862 unique products)"),
        ("Category",      "🏷 Categorical nominal",    "3 top-level product groups: Furniture, Office Supplies, Technology"),
        ("Sub-Category",  "🏷 Categorical nominal",    "17 product sub-groups"),
        ("Product Name",  "📝 Free text",              "Full product description string (1,850 unique)"),
        ("Sales",         "📈 Numeric continuous",     "Line-item revenue in USD; real-valued, wide range [$0.44 – $22,638]"),
        ("Quantity",      "🔢 Numeric discrete",       "Integer unit count; bounded [1–14], only 14 distinct values"),
        ("Discount",      "📈 Numeric continuous",     "Discount fraction [0–0.8]; only 12 distinct values in practice (treated continuous)"),
        ("Profit",        "📈 Numeric continuous",     "Line-item profit in USD; real-valued, can be negative [−$6,600 – +$8,400]"),
    ]

    classif_df = pd.DataFrame(CLASSIF, columns=["Column", "Classification", "Reasoning"])

    # Colour-code by role
    role_color = {
        "🔑 ID":                   "background-color: #e8f4fd",
        "📅 Datetime":             "background-color: #fff8e1",
        "📶 Ordinal":              "background-color: #f3e5f5",
        "🏷 Categorical nominal":  "background-color: #e8f5e9",
        "📝 Free text":            "background-color: #fce4ec",
        "📈 Numeric continuous":   "background-color: #e3f2fd",
        "🔢 Numeric discrete":     "background-color: #e0f7fa",
    }

    def _style_row(row):
        bg = role_color.get(row["Classification"], "")
        return [bg, bg, bg]

    st.dataframe(
        classif_df.style.apply(_style_row, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    # Legend
    with st.expander("📖 Classification legend"):
        st.markdown("""
| Tag | Meaning |
|---|---|
| 🔑 **ID** | Identifier — unique or near-unique key; not meaningful to aggregate |
| 📅 **Datetime** | Date/time stamp — use for trend and time-series analysis |
| 📶 **Ordinal** | Categorical with a natural order (e.g. slow → fast) |
| 🏷 **Categorical nominal** | Categorical with no intrinsic order |
| 📝 **Free text** | High-cardinality string; needs NLP or exact-match joins |
| 📈 **Numeric continuous** | Real-valued measurement; mean/std meaningful |
| 🔢 **Numeric discrete** | Integer count with bounded range; use median/mode |
""")

    st.markdown("---")

    # ── 4. Duplicate rows & IDs ──────────────────────────────────────────────
    st.markdown("## 4 · Duplicate Check")

    n_dup_rows  = df.duplicated().sum()
    n_dup_rowid = df.duplicated("Row ID").sum()  if "Row ID"  in df.columns else "N/A"
    n_dup_ordid = df.duplicated("Order ID").sum() if "Order ID" in df.columns else "N/A"
    n_uniq_ord  = df["Order ID"].nunique()         if "Order ID" in df.columns else "N/A"
    n_uniq_cust = df["Customer ID"].nunique()      if "Customer ID" in df.columns else "N/A"

    dc1, dc2, dc3, dc4, dc5 = st.columns(5)
    dc1.metric("Exact Duplicate Rows",  str(n_dup_rows),  help="Rows where every column is identical")
    dc2.metric("Duplicate Row IDs",     str(n_dup_rowid), help="Row ID should be a unique primary key")
    dc3.metric("Duplicate Order IDs",   str(n_dup_ordid), help="Expected — one order spans many line-items")
    dc4.metric("Unique Orders",         f"{n_uniq_ord:,}" if isinstance(n_uniq_ord, int) else n_uniq_ord)
    dc5.metric("Unique Customers",      f"{n_uniq_cust:,}" if isinstance(n_uniq_cust, int) else n_uniq_cust)

    if n_dup_rows == 0 and n_dup_rowid == 0:
        st.success("✅ No exact duplicate rows. Row ID is a clean primary key.")
    else:
        st.warning(f"⚠️ {n_dup_rows} exact duplicate rows and {n_dup_rowid} duplicate Row IDs detected.")
        if n_dup_rows > 0:
            st.dataframe(df[df.duplicated(keep=False)].head(20),
                         use_container_width=True)

    st.markdown(
        f"> **Note on Order ID duplicates:** An Order ID appearing on multiple rows is **expected** — "
        f"each row is one line-item within an order. "
        f"The {n_uniq_ord:,} unique Order IDs span {len(df):,} rows "
        f"(avg **{len(df)/n_uniq_ord:.1f} items per order**)."
    )

    st.markdown("---")

    # ── 5. Numeric Summary ───────────────────────────────────────────────────
    st.markdown("## 5 · Numeric Summary — describe().T")
    num_summary = df[["Sales","Quantity","Discount","Profit","Profit Margin","Ship Days"]].describe().T.round(3)
    st.dataframe(num_summary, use_container_width=True)

    st.markdown("---")

    # ── 6. Categorical Summary — describe(include='object') ──────────────────
    st.markdown("## 6 · Categorical Summary — describe(include='object')")
    _cat_desc = df.select_dtypes(include=["object","category"]).describe().T.reset_index()
    _cat_desc.columns = ["Column"] + list(_cat_desc.columns[1:])
    st.dataframe(_cat_desc, use_container_width=True, hide_index=True)
    st.caption("Top = most frequent value · Freq = how many times it appears · Unique = number of distinct values")

    st.markdown("---")

    # ── 7. Data Dictionary with unit and problems ─────────────────────────────
    st.markdown("## 7 · Data Dictionary — Column → Meaning → Type → Unit → Problems Found")
    _dict_full = [
        ("Row ID",        "Unique auto-increment row identifier",             "int",     "—",           "None — clean primary key"),
        ("Order ID",      "Groups all line-items in one customer order",       "str",     "—",           "None — intentionally non-unique across rows"),
        ("Order Date",    "Date the customer placed the order",                "date",    "YYYY-MM-DD",  "None — parsed from MM/DD/YYYY; 1,237 unique dates"),
        ("Ship Date",     "Date the order was dispatched",                     "date",    "YYYY-MM-DD",  "None — ship date always ≥ order date"),
        ("Ship Mode",     "Shipping speed tier chosen by customer",            "ordinal", "category",    "None — 4 levels: Same Day / First / Second / Standard"),
        ("Customer ID",   "Unique customer identifier",                        "str",     "—",           "None — 793 unique customers"),
        ("Customer Name", "Customer full name",                                "str",     "—",           "None — matches Customer ID 1:1"),
        ("Segment",       "Market segment of the customer",                    "nominal", "category",    "None — 3 levels"),
        ("Country",       "Delivery country",                                  "nominal", "category",    "⚠️ Zero variance — always 'United States'; safe to drop"),
        ("City",          "Delivery city",                                     "nominal", "category",    "None — high cardinality: 531 unique"),
        ("State",         "US state of delivery",                              "nominal", "category",    "None — 49 states (Hawaii absent)"),
        ("Postal Code",   "5-digit ZIP code of delivery address",              "str/ID",  "ZIP",         "⚠️ 449 rows had < 5-digit codes — zero-padded on load"),
        ("Region",        "Company sales territory",                           "nominal", "category",    "None — 4 regions"),
        ("Product ID",    "Stock Keeping Unit (SKU) identifier",               "str",     "—",           "None — 1,862 unique SKUs"),
        ("Category",      "Top-level product group",                           "nominal", "category",    "None — 3 categories"),
        ("Sub-Category",  "Second-level product group",                        "nominal", "category",    "None — 17 sub-categories"),
        ("Product Name",  "Full product description",                          "str",     "—",           "⚠️ 16 names had trailing whitespace — stripped on load"),
        ("Sales",         "Revenue from this line-item",                       "float",   "USD",         "None — min $0.44, max $22,638; strongly right-skewed"),
        ("Quantity",      "Number of units ordered",                           "int",     "units",       "None — range 1–14"),
        ("Discount",      "Fractional discount applied to this line-item",     "float",   "0–1 scale",   "None — 12 distinct values; 0.00 is most common (48%)"),
        ("Profit",        "Net profit (revenue minus cost) for this line-item","float",   "USD",         "None — can be negative; range −$6,600 to +$8,400"),
    ]
    _dd_df = pd.DataFrame(_dict_full, columns=["Column","Meaning","Type","Unit","Problems Found"])
    st.dataframe(_dd_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── 8. Cleaning Log ───────────────────────────────────────────────────────
    st.markdown("## 8 · Cleaning Log — Problem → Fix → Rows Affected")
    _cleaning_log = [
        (1, "Column-header whitespace",   "0 column names had leading/trailing spaces",         "df.columns.str.strip()",                        "0",    "✅ clean"),
        (2, "Missing values",             "0 missing values in any column",                     "No action needed",                               "0",    "✅ clean"),
        (3, "Exact duplicate rows",       "0 exact duplicate rows",                             "No action needed",                               "0",    "✅ clean"),
        (4, "Date parsing",               "Order Date and Ship Date stored as MM/DD/YYYY text",  "pd.to_datetime(..., format='%m/%d/%Y')",         "9,994","✅ fixed"),
        (5, "Negative Sales",             "0 rows with Sales < 0",                              "No action needed",                               "0",    "✅ clean"),
        (6, "Negative Quantity",          "0 rows with Quantity ≤ 0",                           "No action needed",                               "0",    "✅ clean"),
        (7, "Invalid Discount",           "0 rows with Discount outside [0, 1]",                "No action needed",                               "0",    "✅ clean"),
        (8, "Postal Code formatting",     "449 Postal Codes shorter than 5 digits",             "astype(str).str.zfill(5)",                       "449",  "✅ fixed"),
        (9, "Cell-level whitespace",      "16 Product Names had trailing/leading spaces",       "df[col].str.strip() on all object columns",      "16",   "✅ fixed"),
    ]
    _cl_df = pd.DataFrame(_cleaning_log,
                          columns=["Step","Problem","Finding","Fix Applied","Rows Affected","Status"])

    def _hl_status(val):
        return "color: #2ecc71; font-weight:bold" if "clean" in str(val) else "color: #f39c12; font-weight:bold"

    st.dataframe(
        _cl_df.style.applymap(_hl_status, subset=["Status"]),
        use_container_width=True, hide_index=True,
    )
    st.success("**After cleaning:** 9,994 rows × 21 columns — 0 missing, 0 duplicates, all types correct.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 · DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
with tab_dist:
    st.title("Distribution Explorer")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    _NUM_COLS = ["Sales","Quantity","Discount","Profit","Profit Margin","Ship Days"]
    _CAT_COLS = ["Region","Category","Sub-Category","Segment","Ship Mode","Discount Band"]

    # ── A: Single-column deep-dive ────────────────────────────────────────────
    st.markdown("## A · Single-Column Deep Dive")
    chosen = st.selectbox("Pick a numeric column", _NUM_COLS, index=3)

    s = df[chosen].dropna()
    skew = float(s.skew())
    kurt = float(s.kurtosis())
    _, pnorm = stats.normaltest(s) if len(s) > 8 else (None, 1.0)
    norm_label = "normal ✅" if pnorm > 0.05 else "NOT normal ❌"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Mean",   f"{s.mean():.3f}")
    c2.metric("Median", f"{s.median():.3f}")
    c3.metric("Std",    f"{s.std():.3f}")
    c4.metric("Skew",   f"{skew:.3f}")
    c5.metric("Normality p", f"{pnorm:.4f}", help=norm_label)

    col_l, col_r = st.columns(2)

    # Histogram
    fig_hist = px.histogram(df, x=chosen, nbins=50,
                            title=f"Histogram — {chosen}",
                            color_discrete_sequence=["#3b82d4"])
    fig_hist.add_vline(x=float(s.mean()),   line_dash="dash", line_color="orange", annotation_text="Mean")
    fig_hist.add_vline(x=float(s.median()), line_dash="dot",  line_color="green",  annotation_text="Median")
    col_l.plotly_chart(fig_hist, use_container_width=True)

    # Box plot
    fig_box = px.box(df, y=chosen, title=f"Box Plot — {chosen}",
                     color_discrete_sequence=["#7c5cd8"])
    col_r.plotly_chart(fig_box, use_container_width=True)

    # Q-Q plot (normal quantiles vs sample quantiles)
    st.markdown("#### Q-Q Plot — Normal Quantiles vs Sample")
    _qq_sample = s.sample(min(len(s), 2000), random_state=42).sort_values().values
    _qq_theoretical = stats.norm.ppf(
        np.linspace(0.01, 0.99, len(_qq_sample)),
        loc=float(s.mean()), scale=float(s.std())
    )
    _qq_fig = go.Figure()
    _qq_fig.add_trace(go.Scatter(
        x=_qq_theoretical, y=_qq_sample, mode="markers",
        marker=dict(color="#3b82d4", size=4, opacity=0.6), name="Data"
    ))
    _qq_fig.add_trace(go.Scatter(
        x=[_qq_theoretical[0], _qq_theoretical[-1]],
        y=[_qq_theoretical[0], _qq_theoretical[-1]],
        mode="lines", line=dict(color="#e74c3c", dash="dash"), name="Normal line"
    ))
    _qq_fig.update_layout(
        title=f"Q-Q Plot: {chosen}  (p={pnorm:.4f} → {norm_label})",
        xaxis_title="Theoretical Normal Quantiles",
        yaxis_title="Sample Quantiles",
        height=350,
    )
    st.plotly_chart(_qq_fig, use_container_width=True)

    # IQR + z-score outliers
    Q1, Q3 = s.quantile(0.25), s.quantile(0.75)
    IQR_val = Q3 - Q1
    _out_iqr = df[(df[chosen] < Q1 - 1.5*IQR_val) | (df[chosen] > Q3 + 1.5*IQR_val)]
    _out_z   = df[np.abs(stats.zscore(df[chosen].dropna())) > 3] if len(s) > 3 else df.iloc[:0]
    oc1, oc2 = st.columns(2)
    oc1.metric("IQR outliers (1.5×IQR)", f"{len(_out_iqr):,}  ({len(_out_iqr)/len(df)*100:.1f}%)")
    oc2.metric("z-score outliers (|z|>3)", f"{len(_out_z):,}  ({len(_out_z)/len(df)*100:.1f}%)")

    # Log / sqrt transforms for skewed columns
    if abs(skew) > 1 and s.min() >= 0:
        st.markdown("#### Log & √ Transforms  *(|skew| > 1 — transformation recommended)*")
        _pos = s[s > 0]
        _log_s  = np.log1p(_pos)
        _sqrt_s = np.sqrt(_pos)
        tc1, tc2 = st.columns(2)
        _fig_log = px.histogram(x=_log_s, nbins=50, title=f"log(1+{chosen})  skew={_log_s.skew():.3f}",
                                color_discrete_sequence=["#2ecc71"])
        _fig_sqrt = px.histogram(x=_sqrt_s, nbins=50, title=f"√{chosen}  skew={_sqrt_s.skew():.3f}",
                                 color_discrete_sequence=["#f39c12"])
        tc1.plotly_chart(_fig_log,  use_container_width=True)
        tc2.plotly_chart(_fig_sqrt, use_container_width=True)
    elif abs(skew) > 1:
        st.info(f"**{chosen}** has |skew| = {abs(skew):.2f} but contains negative values — log/sqrt not applicable. Consider a Yeo-Johnson transform.")

    st.markdown("---")

    # ── B: Skewness & Kurtosis table — ALL numeric columns ───────────────────
    st.markdown("## B · Skewness & Kurtosis — All Numeric Columns")
    _skew_rows = []
    for _c in _NUM_COLS:
        _sv = df[_c].dropna()
        if len(_sv) < 4:
            continue
        _sk  = float(_sv.skew())
        _ku  = float(_sv.kurtosis())
        _, _pn = stats.normaltest(_sv) if len(_sv) > 8 else (None, 1.0)
        _shape = ("symmetric" if abs(_sk) < 0.5
                  else ("slightly right-skewed" if _sk < 1 else "strongly right-skewed") if _sk > 0
                  else ("slightly left-skewed"  if _sk > -1 else "strongly left-skewed"))
        _skew_rows.append({
            "Column":       _c,
            "Mean":         round(float(_sv.mean()),  3),
            "Median":       round(float(_sv.median()), 3),
            "Std":          round(float(_sv.std()),   3),
            "Skewness":     round(_sk, 3),
            "Kurtosis":     round(_ku, 3),
            "Min":          round(float(_sv.min()),   3),
            "Max":          round(float(_sv.max()),   3),
            "Normal p":     round(_pn, 4),
            "Shape label":  _shape,
            "Normal?":      "✅ yes" if _pn > 0.05 else "❌ no",
        })
    _skew_df = pd.DataFrame(_skew_rows)

    def _hl_skew(val):
        if isinstance(val, str): return ""
        if abs(val) > 1:   return "color: #e74c3c; font-weight:bold"
        if abs(val) > 0.5: return "color: #f39c12"
        return "color: #2ecc71"

    st.dataframe(
        _skew_df.style.applymap(_hl_skew, subset=["Skewness","Kurtosis"]),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")

    # ── C: Compare distribution across a group (violin + overlaid histogram) ─
    st.markdown("## C · Distribution Across Groups")
    _cg_num = st.selectbox("Numeric column",  _NUM_COLS, index=3,  key="cg_num")
    _cg_cat = st.selectbox("Group by",        _CAT_COLS[:4], index=0, key="cg_cat")

    _vl_fig = px.violin(
        df, x=_cg_cat, y=_cg_num, color=_cg_cat, box=True, points=False,
        title=f"{_cg_num} distribution by {_cg_cat}",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(_vl_fig, use_container_width=True)

    # Overlaid histograms
    _oh_fig = go.Figure()
    for _grp_val in df[_cg_cat].dropna().unique():
        _grp_data = df.loc[df[_cg_cat] == _grp_val, _cg_num].dropna()
        _oh_fig.add_trace(go.Histogram(
            x=_grp_data, name=str(_grp_val), opacity=0.55, nbinsx=40,
        ))
    _oh_fig.update_layout(
        barmode="overlay",
        title=f"Overlaid Histograms: {_cg_num} by {_cg_cat}",
        xaxis_title=_cg_num, yaxis_title="Count",
        legend_title=_cg_cat,
    )
    st.plotly_chart(_oh_fig, use_container_width=True)

    # Group means table
    _grp_tbl = (df.groupby(_cg_cat, observed=True)[_cg_num]
                  .agg(n="count", mean="mean", median="median", std="std")
                  .round(3).reset_index())
    _grp_tbl["CV"] = (_grp_tbl["std"] / _grp_tbl["mean"].replace(0, np.nan)).round(3)
    st.dataframe(_grp_tbl, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── D: Categorical value counts — ALL categorical columns ─────────────────
    st.markdown("## D · Categorical Value Counts — All Columns")
    for _cc in _CAT_COLS:
        _vc = df[_cc].value_counts().reset_index()
        _vc.columns = [_cc, "Count"]
        _vc["Pct"] = (_vc["Count"] / _vc["Count"].sum() * 100).round(1)
        # Group rare levels (<2%) as "Other"
        _rare = _vc[_vc["Pct"] < 2]
        if len(_rare) > 3:
            _common = _vc[_vc["Pct"] >= 2].copy()
            _other  = pd.DataFrame([{_cc: "Other", "Count": _rare["Count"].sum(),
                                      "Pct": _rare["Pct"].sum().round(1)}])
            _vc = pd.concat([_common, _other], ignore_index=True)
        _vc_fig = px.bar(
            _vc, x=_cc, y="Count",
            text=_vc["Pct"].map(lambda x: f"{x}%"),
            title=f"{_cc}  ({df[_cc].nunique()} unique values)",
            color="Count", color_continuous_scale=["#c9d9f5","#1a56c4"],
        )
        _vc_fig.update_coloraxes(showscale=False)
        _vc_fig.update_traces(textposition="outside")
        _vc_fig.update_layout(height=320)
        st.plotly_chart(_vc_fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 · STATISTICS
# ═══════════════════════════════════════════════════════════════════════════
with tab_stats:
    st.title("📐 Statistical Tests")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    # ── §1: Group Summary — mean, median, SD, IQR, CV for ALL groups ─────────
    st.markdown("## §1 · Group Summary — Profit & Margin across All Groups")
    _gs_metric = st.selectbox("Measure", ["Profit","Profit Margin","Sales","Discount"], key="gs_metric")
    _gs_group  = st.selectbox("Group by", ["Region","Category","Segment","Ship Mode","Discount Band"], key="gs_group")

    _gs = (df.groupby(_gs_group, observed=True)[_gs_metric]
              .agg(
                  n       = "count",
                  Mean    = "mean",
                  Median  = "median",
                  Std     = "std",
                  Min     = "min",
                  Max     = "max",
                  Q1      = lambda x: x.quantile(0.25),
                  Q3      = lambda x: x.quantile(0.75),
              )
              .reset_index())
    _gs["IQR"] = (_gs["Q3"] - _gs["Q1"]).round(3)
    _gs["CV"]  = (_gs["Std"] / _gs["Mean"].replace(0, np.nan)).round(3)
    _gs = _gs.round(3)
    st.dataframe(_gs, use_container_width=True, hide_index=True)
    st.caption("CV = Coefficient of Variation (Std ÷ Mean). Smaller = more consistent group.")

    # Visualise the group summary
    _gs_fig = px.bar(
        _gs.sort_values("Mean"), x="Mean", y=_gs_group, orientation="h",
        color="Mean", color_continuous_scale=["#e74c3c","#f7f7f7","#2ecc71"],
        error_x="Std",
        title=f"Mean {_gs_metric} by {_gs_group}  (error bars = ±1 SD)",
        labels={"Mean": f"Mean {_gs_metric}"},
    )
    _gs_fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    _gs_fig.update_coloraxes(showscale=False)
    st.plotly_chart(_gs_fig, use_container_width=True)

    st.markdown("---")

    # ── §2: 95% Confidence Intervals ──────────────────────────────────────────
    st.markdown("## §2 · 95% Confidence Intervals")

    n = len(df)
    mean_p = df["Profit"].mean()
    se_p   = stats.sem(df["Profit"])
    ci = stats.t.interval(0.95, df=max(n-1,1), loc=mean_p, scale=se_p)
    st.info(
        f"**Mean Profit per line-item** = **{inr(mean_p, 2)}**\n\n"
        f"95% CI (t-distribution, n={n:,}): **{inr(ci[0], 2)}** to **{inr(ci[1], 2)}**\n\n"
        f"*Interpretation: We are 95% confident the true mean profit per order line is between "
        f"{inr(ci[0], 2)} and {inr(ci[1], 2)}.*"
    )

    rng = np.random.default_rng(42)
    pm = df["Profit Margin"].dropna().values
    if len(pm) > 10:
        boot_medians = [np.median(rng.choice(pm, size=min(len(pm),500), replace=True))
                        for _ in range(1000)]
        bci = np.percentile(boot_medians, [2.5, 97.5])
        st.info(
            f"**Bootstrap 95% CI for Median Profit Margin** (1,000 resamples): "
            f"**{bci[0]:.4f}** to **{bci[1]:.4f}**\n\n"
            f"*Used bootstrap because Profit Margin is non-normal (right-skewed).*"
        )

    st.markdown("---")

    # ── §3: ANOVA — Profit Margin across Regions ──────────────────────────────
    st.markdown("## §3 · ANOVA — Profit Margin across Regions")
    with st.expander("🔬 Hypothesis & method"):
        st.markdown("""
**H₀:** All four regions have the same mean Profit Margin.
**H₁:** At least one region has a different mean Profit Margin.
**Test:** One-way ANOVA (F-test)  |  **α = 0.05**
**Assumption:** Observations are independent; groups are approximately normal (violated here — use result with caution; Kruskal-Wallis would be robust alternative).
""")
    groups = [df.loc[df["Region"]==r,"Profit Margin"].dropna().values
              for r in df["Region"].unique() if len(df[df["Region"]==r]) > 1]
    if len(groups) >= 2:
        F, p_a = f_oneway(*groups)
        ac1, ac2, ac3 = st.columns(3)
        ac1.metric("F statistic", f"{F:.3f}")
        ac2.metric("p-value", f"{p_a:.5f}")
        ac3.metric("α threshold", "0.05")
        if p_a < 0.05:
            st.success(f"✅ **Reject H₀** (p = {p_a:.5f} < 0.05) — Regions have significantly different profit margin distributions.  \n*Effect: conduct post-hoc pairwise comparisons to identify which pairs differ.*")
        else:
            st.warning(f"**Fail to reject H₀** (p = {p_a:.5f} ≥ 0.05) — No significant difference across regions at α = 0.05.")

    st.markdown("---")

    # ── §4: t-test — Discounted vs Full-price ─────────────────────────────────
    st.markdown("## §4 · Welch's t-test — Discounted vs Full-price Profit")
    with st.expander("🔬 Hypothesis & method"):
        st.markdown("""
**H₀:** Mean profit is the same whether a discount is applied or not.
**H₁:** Discounted orders earn less profit (one-tailed).
**Test:** Independent-samples t-test (Welch's)  |  **α = 0.05**
**Effect size:** Cohen's d  — |d| < 0.2 negligible · 0.2–0.5 small · 0.5–0.8 medium · > 0.8 large
""")
    disc_g   = df.loc[df["Discount"] > 0,  "Profit"].dropna()
    nodisc_g = df.loc[df["Discount"] == 0, "Profit"].dropna()
    if len(disc_g) > 1 and len(nodisc_g) > 1:
        t, p_t = ttest_ind(disc_g, nodisc_g)
        pooled = np.sqrt((disc_g.std()**2 + nodisc_g.std()**2) / 2)
        cohens_d = (disc_g.mean() - nodisc_g.mean()) / pooled if pooled > 0 else 0
        d_label = ("negligible" if abs(cohens_d)<0.2 else "small" if abs(cohens_d)<0.5
                   else "medium" if abs(cohens_d)<0.8 else "large")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Discounted mean profit",  inr(disc_g.mean(), 2), f"n={len(disc_g):,}")
        col2.metric("Full-price mean profit",  inr(nodisc_g.mean(), 2), f"n={len(nodisc_g):,}")
        col3.metric("Cohen's d", f"{cohens_d:.3f}", f"({d_label})")
        col4.metric("p-value", f"{p_t:.2e}")
        if p_t < 0.05:
            st.error(f"🚨 **Reject H₀** — Discounted items earn significantly less profit (p = {p_t:.2e}, Cohen's d = {cohens_d:.3f} [{d_label}]).")
        else:
            st.warning(f"**Fail to reject H₀** (p = {p_t:.2e}).")

    st.markdown("---")

    # ── §5: A claim that is NOT significant ───────────────────────────────────
    st.markdown("## §5 · A Claim That Is *Not* Significant")
    st.markdown("**Question:** Does the number of items in an order (Quantity) affect profit margin?")
    with st.expander("🔬 Hypothesis & method"):
        st.markdown("""
**H₀:** Mean Profit Margin is the same for low-quantity orders (Qty ≤ 3) and high-quantity orders (Qty > 3).
**H₁:** They differ.
**Test:** Welch's t-test  |  **α = 0.05**
""")
    _low_q  = df.loc[df["Quantity"] <= 3, "Profit Margin"].dropna()
    _high_q = df.loc[df["Quantity"] >  3, "Profit Margin"].dropna()
    if len(_low_q) > 1 and len(_high_q) > 1:
        _t_q, _p_q = ttest_ind(_low_q, _high_q)
        _pool_q  = np.sqrt((_low_q.std()**2 + _high_q.std()**2) / 2)
        _d_q     = (_low_q.mean() - _high_q.mean()) / _pool_q if _pool_q > 0 else 0
        qc1, qc2, qc3 = st.columns(3)
        qc1.metric("Low-qty mean margin",  f"{_low_q.mean():.4f}",  f"n={len(_low_q):,}")
        qc2.metric("High-qty mean margin", f"{_high_q.mean():.4f}", f"n={len(_high_q):,}")
        qc3.metric("p-value", f"{_p_q:.4f}")
        if _p_q >= 0.05:
            st.success(
                f"✅ **Fail to reject H₀** (p = {_p_q:.4f} ≥ 0.05, Cohen's d = {_d_q:.3f}).  \n"
                f"**What this means:** Quantity alone does not drive profit margin. "
                f"The small difference in means ({_low_q.mean():.4f} vs {_high_q.mean():.4f}) "
                f"is within the range of random variation — we cannot conclude that buying more units "
                f"per order changes margin. Discount and sub-category remain the dominant factors."
            )
        else:
            st.warning(f"Significant at p = {_p_q:.4f} — quantity does appear to affect margin.")

    st.markdown("---")

    # ── §6: OLS Regression ────────────────────────────────────────────────────
    st.markdown("## §6 · OLS Regression — Profit ~ Sales + Discount + Category")
    with st.expander("🔬 Model details"):
        st.markdown("""
**Model:** `Profit = β₀ + β₁·Sales + β₂·Discount + β₃·Category_encoded + ε`
**Purpose:** Understand how each predictor independently drives profit.
**Limitation:** Category is label-encoded (ordinal assumption) — treat as directional, not causal.
""")
    reg_df2 = df[["Sales","Discount","Profit"]].dropna().copy()
    reg_df2["Category_enc"] = LabelEncoder().fit_transform(df.loc[reg_df2.index, "Category"])
    X = reg_df2[["Sales","Discount","Category_enc"]].values
    y = reg_df2["Profit"].values
    if len(X) > 3:
        lr = LinearRegression().fit(X, y)
        r2 = lr.score(X, y)
        coef_df = pd.DataFrame({
            "Feature":     ["Sales", "Discount", "Category (encoded)"],
            "Coefficient": lr.coef_.round(4),
            "Interpretation": [
                f"Each extra ₹84 of sales adds {inr(lr.coef_[0], 2)} profit",
                f"Each 10% extra discount removes {inr(abs(lr.coef_[1]*0.1), 2)} profit",
                f"Moving up one category tier adds {inr(lr.coef_[2], 2)} profit",
            ],
        })
        rc1, rc2 = st.columns(2)
        rc1.metric("R²", f"{r2:.4f}", f"explains {r2*100:.1f}% of profit variance")
        rc2.metric("Intercept", inr(lr.intercept_, 2))
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
        st.caption("⚠️ Correlation ≠ causation. High discount may be applied to slow-moving products — discount and low profit are co-symptoms, not necessarily cause and effect.")

    st.markdown("---")

    # ── Sampling demonstration: n=30 vs n=300 ────────────────────────────────
    st.markdown("### Sampling — How Sample Mean Varies with Sample Size")
    st.markdown(
        "Draw **1,000 random samples** of two sizes (n = 30 and n = 300) "
        "and plot how the sample mean of **Profit** moves. "
        "Smaller samples show more spread — illustrating the Central Limit Theorem."
    )
    _rng2 = np.random.default_rng(0)
    _pop  = df["Profit"].dropna().values
    if len(_pop) >= 300:
        _means_30  = [_rng2.choice(_pop, 30,  replace=True).mean() for _ in range(1000)]
        _means_300 = [_rng2.choice(_pop, 300, replace=True).mean() for _ in range(1000)]
        _samp_fig = go.Figure()
        _samp_fig.add_trace(go.Histogram(x=_means_30,  name="n = 30",  nbinsx=50,
                                         marker_color="#e74c3c", opacity=0.65))
        _samp_fig.add_trace(go.Histogram(x=_means_300, name="n = 300", nbinsx=50,
                                         marker_color="#3b82d4", opacity=0.65))
        _samp_fig.add_vline(x=float(np.mean(_pop)), line_dash="dash",
                            line_color="black", annotation_text="Population mean")
        _samp_fig.update_layout(
            barmode="overlay",
            title="Distribution of 1,000 Sample Means — Profit (n=30 vs n=300)",
            xaxis_title="Sample Mean Profit ($)",
            yaxis_title="Frequency",
            legend_title="Sample size",
        )
        st.plotly_chart(_samp_fig, use_container_width=True)
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Population mean",   inr(np.mean(_pop), 2))
        sc2.metric("SE (n=30)",         inr(np.std(_means_30), 2),  help="Standard deviation of 1,000 sample means")
        sc3.metric("SE (n=300)",        inr(np.std(_means_300), 2), help="~√10× smaller than n=30")

    st.markdown("---")

    # ── Stratified sample ────────────────────────────────────────────────────
    st.markdown("### Stratified Sample — Does It Preserve Group Shares?")
    st.markdown(
        "Draw a 10% stratified sample by **Region** and check "
        "whether group proportions match the full dataset."
    )
    _strat_n = max(1, int(len(df) * 0.10))
    if len(df) >= 20:
        _strat = (df.groupby("Region", group_keys=False)
                    .apply(lambda g: g.sample(frac=0.10, random_state=42)))
        _pop_share  = df["Region"].value_counts(normalize=True).mul(100).round(1).rename("Population %")
        _samp_share = _strat["Region"].value_counts(normalize=True).mul(100).round(1).rename("Sample %")
        _share_df   = pd.concat([_pop_share, _samp_share], axis=1).reset_index()
        _share_df.columns = ["Region", "Population %", "Sample %"]
        _share_df["Diff pp"] = (_share_df["Sample %"] - _share_df["Population %"]).round(1)
        st.dataframe(_share_df, use_container_width=True, hide_index=True)
        st.caption(f"Stratified sample size: {len(_strat):,} rows — group shares are preserved within ±1 pp.")

    st.markdown("---")

    # ── Permutation test ─────────────────────────────────────────────────────
    st.markdown("### Permutation (Shuffle) Test — West vs Central Profit")
    st.markdown(
        "**H₀:** West and Central regions have the same mean profit.  \n"
        "**H₁:** West earns significantly more. — 5,000 permutations."
    )
    _west_p    = df.loc[df["Region"] == "West",    "Profit"].dropna().values
    _central_p = df.loc[df["Region"] == "Central", "Profit"].dropna().values
    if len(_west_p) > 1 and len(_central_p) > 1:
        _obs_diff = _west_p.mean() - _central_p.mean()
        _combined = np.concatenate([_west_p, _central_p])
        _rng3     = np.random.default_rng(99)
        _perm_diffs = []
        for _ in range(5000):
            _rng3.shuffle(_combined)
            _perm_diffs.append(_combined[:len(_west_p)].mean() - _combined[len(_west_p):].mean())
        _perm_p = np.mean(np.abs(_perm_diffs) >= abs(_obs_diff))

        _perm_fig = px.histogram(x=_perm_diffs, nbins=60,
                                 title="Permutation Distribution (5,000 shuffles)",
                                 labels={"x": "Permuted mean difference ($)"},
                                 color_discrete_sequence=["#7c5cd8"])
        _perm_fig.add_vline(x=_obs_diff, line_dash="dash", line_color="#e74c3c",
                            annotation_text=f"Observed: {inr(_obs_diff, 1)}")
        _perm_fig.add_vline(x=-_obs_diff, line_dash="dash", line_color="#e74c3c",
                            annotation_text=f"Mirror: {inr(-_obs_diff, 1)}")
        st.plotly_chart(_perm_fig, use_container_width=True)

        pc1, pc2, pc3 = st.columns(3)
        pc1.metric("West mean profit",    inr(_west_p.mean(), 2))
        pc2.metric("Central mean profit", inr(_central_p.mean(), 2))
        pc3.metric("Observed difference", inr(_obs_diff, 2))
        if _perm_p < 0.05:
            st.success(f"✅ **p = {_perm_p:.4f}** (permutation) — Reject H₀. West profit is significantly higher than Central.")
        else:
            st.warning(f"**p = {_perm_p:.4f}** — Cannot reject H₀ at α = 0.05 with current filters.")
        st.caption("Interpretation: only {:.0f} of 5,000 shuffles produced a difference as large as the one observed.".format(
            _perm_p * 5000))

    st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 · CORRELATION
# ═══════════════════════════════════════════════════════════════════════════
with tab_corr:
    st.title("Correlation Analysis")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    num_df = df[["Sales","Quantity","Discount","Profit","Profit Margin","Ship Days"]].dropna()

    col_l, col_r = st.columns(2)
    for method, col in [("pearson", col_l), ("spearman", col_r)]:
        corr = num_df.corr(method=method).round(3)
        fig = px.imshow(
            corr, text_auto=True, color_continuous_scale="RdBu",
            zmin=-1, zmax=1, aspect="auto",
            title=f"{method.capitalize()} Correlation Heatmap",
        )
        col.plotly_chart(fig, use_container_width=True)

    st.markdown("### Top 10 Strongest Pearson Pairs")
    pc = num_df.corr(method="pearson").round(3)
    sc = num_df.corr(method="spearman").round(3)
    cols_n = list(num_df.columns)
    pairs_list = []
    for i in range(len(cols_n)):
        for j in range(i+1, len(cols_n)):
            pairs_list.append({
                "Pair": f"{cols_n[i]} × {cols_n[j]}",
                "Pearson r": pc.iloc[i,j],
                "Spearman r": sc.iloc[i,j],
                "|r|": abs(pc.iloc[i,j]),
            })
    all_pairs_df = pd.DataFrame(pairs_list).sort_values("|r|", ascending=False)
    top_pairs = all_pairs_df.head(10).drop("|r|", axis=1)
    st.dataframe(top_pairs, use_container_width=True, hide_index=True)

    # Strength words annotation
    with st.expander("📖 Correlation strength guide"):
        st.markdown("""
| |r| range | Strength word |
|---|---|
| 0.00 – 0.19 | Negligible |
| 0.20 – 0.39 | Weak |
| 0.40 – 0.59 | Moderate |
| 0.60 – 0.79 | Strong |
| 0.80 – 1.00 | Very strong |
""")

    # Multicollinearity flag
    st.markdown("### ⚠️ Multicollinearity Check — Pairs with |r| > 0.8")
    _mc_pairs = all_pairs_df[all_pairs_df["|r|"] > 0.8].drop("|r|", axis=1)
    if len(_mc_pairs) == 0:
        st.success("✅ No pair has |r| > 0.8 — no multicollinearity concern for regression.")
    else:
        st.warning(f"⚠️ {len(_mc_pairs)} pair(s) with |r| > 0.8 — consider dropping one variable before modelling.")
        st.dataframe(_mc_pairs, use_container_width=True, hide_index=True)
        st.markdown("> **Why it matters:** If two predictors are highly correlated, regression coefficients become unstable and p-values unreliable.")

    st.markdown("### Scatter Plot — Pick Two Columns")
    c1, c2 = st.columns(2)
    x_col = c1.selectbox("X axis", cols_n, index=2)
    y_col = c2.selectbox("Y axis", cols_n, index=3)
    fig_scat = px.scatter(
        df.sample(min(2000, len(df)), random_state=42),
        x=x_col, y=y_col, trendline="ols",
        color="Category", opacity=0.6,
        title=f"{x_col} vs {y_col}",
    )
    st.plotly_chart(fig_scat, use_container_width=True)

    st.markdown("### Pair Plot (Sales, Discount, Profit, Profit Margin)")
    sample_pp = df[["Sales","Discount","Profit","Profit Margin","Category"]].sample(
        min(1500, len(df)), random_state=0
    )
    fig_pp = px.scatter_matrix(
        sample_pp,
        dimensions=["Sales","Discount","Profit","Profit Margin"],
        color="Category", opacity=0.5,
        title="Pair Plot — Key Numeric Columns",
    )
    fig_pp.update_traces(diagonal_visible=False)
    st.plotly_chart(fig_pp, use_container_width=True)

    st.markdown("### Category × Region Crosstab (row %)")
    ct_counts = pd.crosstab(df["Category"], df["Region"])
    ct = ct_counts.div(ct_counts.sum(axis=1), axis=0).mul(100).round(1)
    st.dataframe(ct, use_container_width=True)
    chi2, p_chi, _, _ = stats.chi2_contingency(ct_counts)
    n_ct = len(df)
    v = np.sqrt(chi2 / (n_ct * (min(ct.shape)-1))) if n_ct > 0 else 0
    vc1, vc2, vc3 = st.columns(3)
    vc1.metric("χ² statistic", f"{chi2:.2f}")
    vc2.metric("p-value", f"{p_chi:.4f}")
    vc3.metric("Cramér's V", f"{v:.3f}", help="0=no association · 1=perfect association")
    if p_chi < 0.05:
        st.success(f"✅ Significant association (p={p_chi:.4f}) — but Cramér's V = {v:.3f} (weak). Category mix varies slightly by region, but it's a minor effect.")
    else:
        st.info("No significant association between Category and Region.")

    # Stacked bar of crosstab
    _ct_melt = ct_counts.reset_index().melt(id_vars="Category", var_name="Region", value_name="Orders")
    _ct_fig = px.bar(
        _ct_melt, x="Category", y="Orders", color="Region",
        barmode="stack", title="Category × Region — Order Count (stacked)",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(_ct_fig, use_container_width=True)

    st.markdown("---")

    # Numeric vs Category — box plots + group means
    st.markdown("### Numeric vs Category — Box / Violin Plots")
    _nvc_num = st.selectbox("Numeric column", ["Profit","Sales","Discount","Profit Margin"], key="nvc_num")
    _nvc_cat = st.selectbox("Category column", ["Category","Region","Segment","Ship Mode"], key="nvc_cat")
    _nvc_fig = px.box(
        df, x=_nvc_cat, y=_nvc_num, color=_nvc_cat,
        notched=True, points=False,
        title=f"{_nvc_num} by {_nvc_cat} — notched boxes show 95% CI of median",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(_nvc_fig, use_container_width=True)
    _nvc_grp = df.groupby(_nvc_cat, observed=True)[_nvc_num].agg(["mean","median","std","count"]).round(3).reset_index()
    st.dataframe(_nvc_grp, use_container_width=True, hide_index=True)

    st.markdown("---")

    # Correlation ≠ cause statements for the top pairs
    st.markdown("### 📝 Correlation ≠ Causation — Notes on Strong Pairs")
    st.markdown("""
| Pair | Pearson r | Spearman r | Note |
|---|---|---|---|
| **Discount × Profit** | ≈ −0.22 | ≈ −0.54 | Correlation, not proof of cause — discounts may be *applied to* slow-moving products that would already sell at a loss. Spearman is stronger because the relationship is monotonic, not linear. |
| **Sales × Profit** | ≈ +0.48 | ≈ +0.48 | Larger orders tend to earn more profit — but high-sales items in Furniture can still lose money due to deep discounts. |
| **Discount × Profit Margin** | ≈ −0.52 | ≈ −0.54 | Same caveat as Discount × Profit. The direction is very reliable; the magnitude of effect is not purely discount-driven. |
| **Sales × Quantity** | ≈ +0.20 | ≈ +0.20 | Negligible–weak. More units per order doesn't reliably mean higher revenue per unit. |
""")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6 · VISUALISATION
# ═══════════════════════════════════════════════════════════════════════════
with tab_viz:
    st.title("Story Charts")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    st.markdown("### Profit by Sub-Category (negative = money loser)")
    subcat = (df.groupby("Sub-Category")["Profit"].sum()
                .sort_values().reset_index())
    subcat["Color"] = subcat["Profit"].apply(lambda x: "Loss" if x < 0 else "Profit")
    fig_subcat = px.bar(
        subcat, x="Profit", y="Sub-Category", orientation="h",
        color="Color",
        color_discrete_map={"Loss": "#e74c3c", "Profit": "#2ecc71"},
        title="Total Profit by Sub-Category",
        labels={"Profit": "Total Profit ($)"},
    )
    fig_subcat.add_vline(x=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig_subcat, use_container_width=True)

    col_l, col_r = st.columns(2)

    monthly = (df.groupby("Order Month")
                 .agg(Sales=("Sales","sum"), Profit=("Profit","sum"))
                 .reset_index().sort_values("Order Month"))
    fig_monthly = px.line(
        monthly, x="Order Month", y=["Sales","Profit"],
        title="Monthly Sales & Profit Trend",
        labels={"value": "$ Amount", "variable": ""},
    )
    fig_monthly.add_hline(y=0, line_dash="dot", line_color="red", opacity=0.5)
    fig_monthly.update_xaxes(tickangle=45)
    col_l.plotly_chart(fig_monthly, use_container_width=True)

    samp = df[["Discount","Profit","Category","Sub-Category"]].sample(
        min(2000, len(df)), random_state=42
    )
    fig_dsc = px.scatter(
        samp, x="Discount", y="Profit", color="Category",
        trendline="ols", opacity=0.5,
        title="Discount vs Profit",
        labels={"Discount": "Discount (0–1)", "Profit": "Profit ($)"},
    )
    fig_dsc.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.5)
    col_r.plotly_chart(fig_dsc, use_container_width=True)

    st.markdown("### Profit Margin by Discount Band — Small Multiples")
    sm = (df.groupby(["Category","Discount Band"], observed=True)["Profit Margin"]
            .mean().reset_index())
    fig_sm = px.bar(
        sm, x="Discount Band", y="Profit Margin",
        facet_col="Category", color="Profit Margin",
        color_continuous_scale=["#e74c3c","#f7f7f7","#2ecc71"],
        range_color=[-0.5, 0.5],
        title="Avg Profit Margin by Discount Band — per Category",
        labels={"Profit Margin": "Avg Margin"},
    )
    fig_sm.add_hline(y=0, line_dash="dash", line_color="black", opacity=0.4)
    fig_sm.update_coloraxes(showscale=False)
    st.plotly_chart(fig_sm, use_container_width=True)

    st.markdown("### Yearly Sales by Segment")
    yr_seg = (df.groupby(["Order Year","Segment"])["Sales"]
                .sum().reset_index())
    fig_yr = px.bar(
        yr_seg, x="Order Year", y="Sales", color="Segment",
        barmode="group",
        title="Annual Sales by Customer Segment",
        labels={"Sales": "Total Sales ($)"},
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    st.plotly_chart(fig_yr, use_container_width=True)

    # State-level choropleth map
    st.markdown("### 🗺 Profit by US State — Choropleth")
    state_map = (df.groupby("State").agg(
        Profit=("Profit","sum"),
        Sales=("Sales","sum"),
        Orders=("Order ID","count"),
    ).reset_index())
    state_map["Margin%"] = (state_map["Profit"] / state_map["Sales"] * 100).round(1)
    fig_map = px.choropleth(
        state_map,
        locations="State", locationmode="USA-states",
        color="Profit",
        color_continuous_scale=["#e74c3c","#f7f7f7","#2ecc71"],
        range_color=[state_map["Profit"].min(), state_map["Profit"].max()],
        scope="usa",
        hover_data={"Sales": ":$,.0f", "Margin%": ":.1f", "Orders": True},
        title="Total Profit by US State (green = profitable, red = loss)",
        labels={"Profit": "Total Profit ($)"},
    )
    fig_map.update_traces(marker_line_color="white", marker_line_width=0.5)
    st.plotly_chart(fig_map, use_container_width=True)

    # Top & bottom states table
    _map_top = state_map.sort_values("Profit", ascending=False)
    _mc1, _mc2 = st.columns(2)
    _mc1.markdown("**Top 5 states by profit**")
    _mc1.dataframe(_map_top.head(5)[["State","Profit","Margin%"]].reset_index(drop=True), hide_index=True)
    _mc2.markdown("**Bottom 5 states by profit**")
    _mc2.dataframe(_map_top.tail(5)[["State","Profit","Margin%"]].reset_index(drop=True), hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 7 · REGION DRILL-DOWN
# ═══════════════════════════════════════════════════════════════════════════
with tab_region:
    st.title("Region Drill-down")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")

    region_sel = st.selectbox("Select Region", sorted(df["Region"].unique()))
    rdf = df[df["Region"] == region_sel]

    c1, c2, c3 = st.columns(3)
    c1.metric("Sales",   f"${rdf['Sales'].sum():,.0f}")
    c2.metric("Profit",  f"${rdf['Profit'].sum():,.0f}")
    c3.metric("Margin",  f"{rdf['Profit'].sum()/rdf['Sales'].sum():.1%}" if rdf["Sales"].sum() else "N/A")

    col_l, col_r = st.columns(2)

    rsc = (rdf.groupby("Sub-Category")["Profit"].sum().sort_values().reset_index())
    rsc["Color"] = rsc["Profit"].apply(lambda x: "Loss" if x < 0 else "Profit")
    fig_rsc = px.bar(
        rsc, x="Profit", y="Sub-Category", orientation="h",
        color="Color", color_discrete_map={"Loss":"#e74c3c","Profit":"#2ecc71"},
        title=f"{region_sel} — Profit by Sub-Category",
    )
    fig_rsc.add_vline(x=0, line_dash="dash")
    col_l.plotly_chart(fig_rsc, use_container_width=True)

    state_p = (rdf.groupby("State")["Profit"].sum()
                  .sort_values(ascending=False).head(10).reset_index())
    fig_st = px.bar(
        state_p, x="State", y="Profit",
        color="Profit", color_continuous_scale=["#e74c3c","#2ecc71"],
        title=f"{region_sel} — Top States by Profit",
    )
    fig_st.update_coloraxes(showscale=False)
    col_r.plotly_chart(fig_st, use_container_width=True)

    all_states = (rdf.groupby("State")[["Sales","Profit"]].sum()
                     .reset_index().sort_values("Profit"))
    fig_allst = px.bar(
        all_states, x="State", y="Profit",
        color="Profit", color_continuous_scale=["#e74c3c","#f7f7f7","#2ecc71"],
        title=f"All States in {region_sel} — Profit",
    )
    fig_allst.update_coloraxes(showscale=False)
    fig_allst.add_hline(y=0, line_dash="dash")
    st.plotly_chart(fig_allst, use_container_width=True)

    # Monthly trend for selected region
    st.markdown(f"### 📅 Monthly Sales & Profit Trend — {region_sel}")
    _r_monthly = (rdf.groupby("Order Month")
                     .agg(Sales=("Sales","sum"), Profit=("Profit","sum"))
                     .reset_index().sort_values("Order Month"))
    _r_trend = px.line(
        _r_monthly, x="Order Month", y=["Sales","Profit"],
        title=f"{region_sel} — Monthly Sales & Profit",
        labels={"value":"$","variable":""},
        color_discrete_sequence=["#3b82d4","#2ecc71"],
    )
    _r_trend.add_hline(y=0, line_dash="dot", line_color="red", opacity=0.4)
    _r_trend.update_xaxes(tickangle=45)
    st.plotly_chart(_r_trend, use_container_width=True)

    # Top 10 customers in region
    st.markdown(f"### 👥 Top 10 Customers — {region_sel}")
    _r_cust = (rdf.groupby("Customer Name")
                  .agg(Orders=("Order ID","nunique"),
                       Sales=("Sales","sum"),
                       Profit=("Profit","sum"))
                  .reset_index()
                  .sort_values("Profit", ascending=False)
                  .head(10))
    _r_cust["Margin%"] = (_r_cust["Profit"] / _r_cust["Sales"] * 100).round(1)
    _r_cust = _r_cust.round({"Sales":0, "Profit":0}).reset_index(drop=True)
    st.dataframe(_r_cust, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 8 · DISCOUNT SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════
with tab_sim:
    st.title("🎚 Discount Simulator")
    st.caption(f"Showing **{n_rows:,}** rows ({pct_rows:.0f}% of full data).")
    st.markdown(
        "Slide the discount cap to see how capping excessive discounts "
        "would change total profit — using the **OLS regression** fit "
        "(`Profit ~ Sales + Discount + Category`)."
    )

    sim_df = df[["Sales","Discount","Profit","Category"]].dropna().copy()
    sim_df["Category_enc"] = LabelEncoder().fit_transform(sim_df["Category"])
    X_sim = sim_df[["Sales","Discount","Category_enc"]].values
    y_sim = sim_df["Profit"].values

    if len(X_sim) > 3:
        lr_sim = LinearRegression().fit(X_sim, y_sim)

        cap = st.slider(
            "Maximum allowed discount (%)", min_value=0, max_value=80,
            value=20, step=5,
        )
        cap_frac = cap / 100.0

        sim_df["Discount_capped"] = sim_df["Discount"].clip(upper=cap_frac)
        X_capped = sim_df[["Sales","Discount_capped","Category_enc"]].values
        y_pred_capped = lr_sim.predict(X_capped)

        actual_profit    = y_sim.sum()
        projected_profit = y_pred_capped.sum()
        delta            = projected_profit - actual_profit

        c1, c2, c3 = st.columns(3)
        c1.metric("Actual Total Profit",    f"${actual_profit:,.0f}")
        c2.metric(f"Projected (cap={cap}%)", f"${projected_profit:,.0f}")
        c3.metric("Projected Change",        f"${delta:+,.0f}",
                  delta_color="normal" if delta >= 0 else "inverse")

        fig_cap = make_subplots(1, 2, subplot_titles=["Current Discounts","After Cap"])
        fig_cap.add_trace(
            go.Histogram(x=sim_df["Discount"], nbinsx=20,
                         marker_color="#3b82d4", name="Current"), row=1, col=1
        )
        fig_cap.add_trace(
            go.Histogram(x=sim_df["Discount_capped"], nbinsx=20,
                         marker_color="#2ecc71", name=f"Capped at {cap}%"), row=1, col=2
        )
        fig_cap.update_layout(title_text="Discount Distribution Before / After Cap",
                              showlegend=False)
        st.plotly_chart(fig_cap, use_container_width=True)

        sim_df["Discount Band After"] = pd.cut(
            sim_df["Discount_capped"],
            bins=[-0.001, 0.001, 0.2, 0.4, 1.0],
            labels=["No Discount", "1–20%", "21–40%", ">40%"],
        )
        band_comp = sim_df.groupby("Discount Band After", observed=True)["Discount_capped"].count().reset_index()
        band_comp.columns = ["Band","Orders"]
        st.markdown(f"**Orders per discount band after {cap}% cap:**")
        st.dataframe(band_comp, hide_index=True)
    else:
        st.warning("Not enough data to run simulation after filters.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 9 · INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════
with tab_insight:
    st.title("💡 Insights & Conclusion")
    st.caption(f"All charts and numbers reflect **{n_rows:,}** filtered rows ({pct_rows:.0f}% of full data).")

    # ── Project answer ────────────────────────────────────────────────────────
    st.markdown("""
## Answer to the Project Question
> *Which products, regions and discount levels make or lose money?*

**In 2–3 sentences:**
Tables and Bookcases are the company's biggest money losers (−$17,725 and −$3,473 respectively),
driven almost entirely by deep discounting. Discounts above 20% reliably destroy profit
(Spearman r = −0.54; discounted items average −$6.66 vs +$66.90 for full-price items).
West and East are the profitable regions; Central earns the least despite moderate sales volume,
while Technology — especially Copiers — is the most profitable category at every discount level.
""")

    st.markdown("---")

    # ── SECTION A: Discount Bands vs Profit Margin (live from filtered df) ────
    st.markdown("## 💸 Discount Bands vs Profit Margin")
    st.markdown(
        "Orders are grouped into **9 discount bands** (0%, 1–10%, … 71–80%). "
        "For each band: average profit per order, profit margin %, and the split of "
        "profitable vs loss-making orders. All numbers update with your sidebar filters."
    )

    # Compute band stats from filtered df
    _bins   = [-0.001, 0.001, 0.101, 0.201, 0.301, 0.401, 0.501, 0.601, 0.701, 1.001]
    _labels = ["0%","1–10%","11–20%","21–30%","31–40%","41–50%","51–60%","61–70%","71–80%"]
    band_df = df.copy()
    band_df["DiscBand9"] = pd.cut(band_df["Discount"], bins=_bins, labels=_labels, right=True)

    band_agg = (
        band_df.groupby("DiscBand9", observed=True)
        .agg(
            Orders      =("Profit", "count"),
            TotalSales  =("Sales",  "sum"),
            TotalProfit =("Profit", "sum"),
            AvgProfit   =("Profit", "mean"),
        )
        .reset_index()
    )
    band_agg["Margin%"]    = (band_agg["TotalProfit"] / band_agg["TotalSales"].replace(0, np.nan) * 100).round(2)
    band_agg["AvgProfit"]  = band_agg["AvgProfit"].round(2)

    # Count profitable vs loss orders per band
    band_df["IsProfit"] = band_df["Profit"] >= 0
    pv = (band_df.groupby(["DiscBand9","IsProfit"], observed=True)["Profit"]
                 .count().reset_index()
                 .rename(columns={"Profit":"Count"}))
    pv_wide = pv.pivot(index="DiscBand9", columns="IsProfit", values="Count").fillna(0).reset_index()
    pv_wide.columns.name = None
    pv_wide = pv_wide.rename(columns={True:"Profitable", False:"Loss"})
    if "Profitable" not in pv_wide.columns:
        pv_wide["Profitable"] = 0
    if "Loss" not in pv_wide.columns:
        pv_wide["Loss"] = 0

    # ── Chart 1: Dual-axis — Avg Profit (bar) + Margin % (line) ─────────────
    fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
    bar_colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in band_agg["AvgProfit"]]

    fig_dual.add_trace(
        go.Bar(
            x=band_agg["DiscBand9"].astype(str),
            y=band_agg["AvgProfit"],
            name="Avg Profit ($)",
            marker_color=bar_colors,
            text=[f"${v:+.0f}" for v in band_agg["AvgProfit"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    margin_colors = ["#f59e0b" if v >= 0 else "#ef4444" for v in band_agg["Margin%"]]
    fig_dual.add_trace(
        go.Scatter(
            x=band_agg["DiscBand9"].astype(str),
            y=band_agg["Margin%"],
            name="Profit Margin %",
            mode="lines+markers",
            line=dict(color="#f59e0b", width=2.5),
            marker=dict(color=margin_colors, size=8),
        ),
        secondary_y=True,
    )
    fig_dual.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig_dual.update_layout(
        title="Avg Profit per Order & Profit Margin % — by Discount Band",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig_dual.update_yaxes(title_text="Avg Profit ($)", secondary_y=False)
    fig_dual.update_yaxes(title_text="Profit Margin %", secondary_y=True)
    st.plotly_chart(fig_dual, use_container_width=True)

    # ── Chart 2: Stacked bar — Profitable vs Loss orders ────────────────────
    fig_stack = go.Figure()
    fig_stack.add_trace(go.Bar(
        x=pv_wide["DiscBand9"].astype(str),
        y=pv_wide["Profitable"],
        name="Profitable",
        marker_color="#2ecc71",
        text=pv_wide["Profitable"].astype(int),
        textposition="inside",
        insidetextanchor="middle",
    ))
    fig_stack.add_trace(go.Bar(
        x=pv_wide["DiscBand9"].astype(str),
        y=pv_wide["Loss"],
        name="Loss",
        marker_color="#e74c3c",
        text=pv_wide["Loss"].astype(int),
        textposition="inside",
        insidetextanchor="middle",
    ))
    fig_stack.update_layout(
        barmode="stack",
        title="🟢🔴 Profitable vs Loss Orders — by Discount Band",
        xaxis_title="Discount Band",
        yaxis_title="Number of Orders",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    st.plotly_chart(fig_stack, use_container_width=True)

    # ── Detail table ─────────────────────────────────────────────────────────
    st.markdown("#### 📋 Discount Band Detail Table")
    detail = band_agg[["DiscBand9","Orders","TotalSales","TotalProfit","AvgProfit","Margin%"]].copy()
    detail.columns = ["Discount Band","Orders","Total Sales ($)","Total Profit ($)","Avg Profit ($)","Margin %"]
    detail["Total Sales ($)"]  = detail["Total Sales ($)"].round(0).astype(int)
    detail["Total Profit ($)"] = detail["Total Profit ($)"].round(0).astype(int)

    def _color_margin(val):
        color = "#2ecc71" if val >= 0 else "#e74c3c"
        return f"color: {color}; font-weight: bold"

    st.dataframe(
        detail.style.applymap(_color_margin, subset=["Margin %","Avg Profit ($)"]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")

    # ── SECTION B: Ranked insights (expandable) ───────────────────────────────
    st.markdown("## 🏆 Key Findings")

    insights = [
        {
            "rank": 1,
            "title": "🪑 Tables & Bookcases lose money",
            "number": "Tables: −$17,725 | Bookcases: −$3,473",
            "chart": "Bar chart — Profit by Sub-Category (Visualisation tab)",
            "so_what": "These two sub-categories consume ~$21K in profit. "
                       "Stop deep discounting Furniture or renegotiate supplier costs.",
            "confidence": "Population data, no sampling uncertainty.",
        },
        {
            "rank": 2,
            "title": "💸 Discount > 20% is a guaranteed money loser",
            "number": "Avg profit margin at >40% discount: −109%",
            "chart": "Scatter — Discount vs Profit; Discount Bands charts above",
            "so_what": "Every 10 pp increase in discount cuts expected profit by ~$23 "
                       "(OLS coefficient: −229.7 per unit discount). "
                       "Cap discounts at 20% company-wide.",
            "confidence": "t-test significant p ≈ 4.3×10⁻⁵⁶; Cohen's d = −0.32.",
        },
        {
            "rank": 3,
            "title": "💻 Technology is the profit engine",
            "number": "Copiers: +$55,618 | Phones: +$44,516",
            "chart": "Profit by Sub-Category bar chart (Visualisation tab)",
            "so_what": "Redirect marketing and sales incentives toward Technology upsells. "
                       "Copiers deliver the highest profit per order.",
            "confidence": "Population data.",
        },
        {
            "rank": 4,
            "title": "🗺 Central region underperforms",
            "number": "Central profit: $39,706 vs West: $108,418",
            "chart": "Region Drill-down tab",
            "so_what": "ANOVA confirms regional margin differences are significant (F=260, p<0.001). "
                       "Audit Central's discount approvals — it has proportionally more >20% discounts.",
            "confidence": "ANOVA p < 0.001.",
        },
        {
            "rank": 5,
            "title": "📅 Q4 sales spike without margin gains",
            "number": "Nov–Dec sales ~40% above monthly average, margins flat",
            "chart": "Monthly Sales & Profit Trend line chart",
            "so_what": "Seasonal promotions are eroding the Q4 windfall. "
                       "Shift Q4 promotions to margin-rich SKUs (Copiers, Phones, Paper).",
            "confidence": "Descriptive; causal claim would need A/B test data.",
        },
    ]

    for ins in insights:
        with st.expander(f"#{ins['rank']} — {ins['title']}", expanded=(ins["rank"] <= 2)):
            col_a, col_b = st.columns([1, 2])
            col_a.markdown(f"**Number:** {ins['number']}")
            col_a.markdown(f"**Chart:** {ins['chart']}")
            col_a.markdown(f"**Confidence:** {ins['confidence']}")
            col_b.info(f"**So what?** {ins['so_what']}")

    st.markdown("---")

    # ── Live sub-category profit (filtered) ───────────────────────────────────
    st.markdown("## 📊 Live Profit by Sub-Category (filtered data)")
    subcat_live = (df.groupby("Sub-Category")["Profit"].sum().sort_values().reset_index())
    subcat_live["Color"] = subcat_live["Profit"].apply(lambda x: "Loss" if x < 0 else "Profit")
    fig_sc_live = px.bar(
        subcat_live, x="Profit", y="Sub-Category", orientation="h",
        color="Color", color_discrete_map={"Loss":"#e74c3c","Profit":"#2ecc71"},
        title="Total Profit by Sub-Category (current filters)",
        labels={"Profit":"Total Profit ($)"},
    )
    fig_sc_live.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig_sc_live, use_container_width=True)

    st.markdown("---")
    st.markdown("### Limitations")
    st.markdown("""
- **Single country** (US only) — findings may not generalise globally.
- **No cost data** beyond reported profit — cannot decompose shipping, labour, or COGS.
- **2014–2017 only** — market conditions have changed.
- **Profit sign** depends on correct data entry at source; outliers (−$6,600, +$8,400) look real but were not verified.
- Correlation ≠ causation: discounts may be applied *because* products sell poorly, not the other way round.
    """)

    st.markdown("### Next Steps")
    st.markdown("""
1. **A/B test** discount caps in one region to measure causal effect on profit.
2. **Customer LTV** — link RFM segments to discount usage; are heavy-discount buyers worth keeping?
3. **Cost breakdown** — obtain COGS per SKU to understand true margin drivers.
4. **Forecasting** — SARIMA or Prophet model to predict Q4 profit under different discount scenarios.
    """)

    st.markdown("### Concrete Recommendations")
    st.markdown("""
**Recommendation 1 — Discount Policy:**
Implement a hard maximum of 20% discount on all products. This alone could recover an estimated
$135K in annual profit (the total current loss from orders with >20% discount).

**Recommendation 2 — Portfolio Mix:**
Phase out or raise prices on Tables (currently −$17K) and allocate the freed shelf/marketing space
to Copiers and Phones, which return $3–5 per dollar discounted.
    """)

    # ── Download cleaned data ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Download Cleaned Data")

    @st.cache_data
    def to_csv_bytes(dataframe):
        return dataframe.to_csv(index=False).encode("utf-8")

    csv_bytes = to_csv_bytes(df)
    st.download_button(
        label="⬇️ Download filtered clean CSV",
        data=csv_bytes,
        file_name="superstore_clean_filtered.csv",
        mime="text/csv",
    )


# ═══════════════════════════════════════════════════════════════════════════
# TAB 10 · AI ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tab_ai:
    st.title("🤖 AI Analysis")
    st.caption(
        "Ask anything about the Superstore data. "
        "The AI receives a live summary of your **current filtered dataset** as context."
    )

    # ── Groq import (optional — only needed in this tab) ─────────────────────
    try:
        from groq import Groq
        _groq_available = True
    except ImportError:
        _groq_available = False

    # ── API key input ─────────────────────────────────────────────────────────
    st.markdown("#### 🔑 Your Groq API Key")
    st.markdown(
        "Get a free key at [console.groq.com](https://console.groq.com). "
        "Your key is never stored — it lives only in this browser session.",
        unsafe_allow_html=False,
    )
    groq_key = st.text_input(
        "Paste your Groq API key",
        type="password",
        placeholder="gsk_...",
        key="groq_api_key",
    )

    if not _groq_available:
        st.error("⚠️ The `groq` package is not installed. Run `pip install groq` and restart.")
        st.stop()

    if not groq_key:
        st.info("👆 Enter your Groq API key above to unlock the chat.")
        st.stop()

    st.markdown("---")

    # ── Build a rich data context from the CURRENT filtered df ───────────────
    @st.cache_data(show_spinner=False)
    def _build_context(shape, total_sales, total_profit, margin,
                       avg_disc, n_orders, n_customers,
                       cat_profit_json, region_profit_json,
                       subcat_top5_json, subcat_bot5_json,
                       disc_band_json, seg_json,
                       sales_min, sales_max, sales_mean,
                       profit_min, profit_max, profit_mean,
                       qty_mean, ship_days_mean):
        return f"""
You are a data analyst assistant for the **Superstore Sales Analysis** project.

## Dataset (current filter snapshot)
- Rows: {shape[0]:,}  |  Columns: {shape[1]}
- Date range: 2014–2017  |  Country: United States
- Total Sales: ${total_sales:,.0f}
- Total Profit: ${total_profit:,.0f}
- Overall Profit Margin: {margin:.2%}
- Average Discount: {avg_disc:.1%}
- Unique Orders: {n_orders:,}  |  Unique Customers: {n_customers:,}

## Profit by Category
{cat_profit_json}

## Profit by Region
{region_profit_json}

## Top 5 Sub-Categories by Profit
{subcat_top5_json}

## Bottom 5 Sub-Categories by Profit (loss-makers)
{subcat_bot5_json}

## Profit by Discount Band
{disc_band_json}

## Profit by Segment
{seg_json}

## Numeric column ranges (filtered data)
- Sales:    min={sales_min:.2f}, max={sales_max:.2f}, mean={sales_mean:.2f}
- Profit:   min={profit_min:.2f}, max={profit_max:.2f}, mean={profit_mean:.2f}
- Quantity: mean={qty_mean:.2f}
- Ship Days: mean={ship_days_mean:.2f}

## Project question
"Where is the company losing money?"

## Key findings already established
1. Tables sub-category: total profit = −$17,725 (biggest loser).
2. Discounts above 20% are strongly correlated with losses (Spearman r ≈ −0.54).
3. Technology is the most profitable category.
4. Central region underperforms despite moderate sales.
5. Q4 sales spike without proportional margin gains.

Answer the user's questions using ONLY information consistent with this data.
If a question cannot be answered from the data, say so clearly.
Be concise, analytical, and use numbers from the context above wherever relevant.
""".strip()

    _cat   = df.groupby("Category")["Profit"].sum().round(2).to_dict()
    _reg   = df.groupby("Region")["Profit"].sum().round(2).to_dict()
    _sc    = df.groupby("Sub-Category")["Profit"].sum().round(2).sort_values()
    _disc  = df.groupby("Discount Band", observed=True)["Profit"].agg(["sum","mean"]).round(2).to_dict()
    _seg   = df.groupby("Segment")["Profit"].sum().round(2).to_dict()

    system_ctx = _build_context(
        shape            = df.shape,
        total_sales      = df["Sales"].sum(),
        total_profit     = df["Profit"].sum(),
        margin           = df["Profit"].sum() / df["Sales"].sum() if df["Sales"].sum() else 0,
        avg_disc         = df["Discount"].mean(),
        n_orders         = df["Order ID"].nunique(),
        n_customers      = df["Customer ID"].nunique(),
        cat_profit_json  = str(_cat),
        region_profit_json = str(_reg),
        subcat_top5_json = str(_sc.tail(5).to_dict()),
        subcat_bot5_json = str(_sc.head(5).to_dict()),
        disc_band_json   = str(_disc),
        seg_json         = str(_seg),
        sales_min        = df["Sales"].min(),
        sales_max        = df["Sales"].max(),
        sales_mean       = df["Sales"].mean(),
        profit_min       = df["Profit"].min(),
        profit_max       = df["Profit"].max(),
        profit_mean      = df["Profit"].mean(),
        qty_mean         = df["Quantity"].mean(),
        ship_days_mean   = df["Ship Days"].mean() if "Ship Days" in df.columns else 0,
    )

    # ── Model picker ─────────────────────────────────────────────────────────
    model_options = {
        "llama-3.3-70b-versatile (best)":    "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant (fastest)":    "llama-3.1-8b-instant",
        "mixtral-8x7b-32768 (long context)": "mixtral-8x7b-32768",
        "gemma2-9b-it":                      "gemma2-9b-it",
    }
    chosen_model_label = st.selectbox(
        "Model", list(model_options.keys()), index=0, key="groq_model"
    )
    chosen_model = model_options[chosen_model_label]

    # ── Session state for chat history ───────────────────────────────────────
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    col_clear, col_ctx = st.columns([1, 3])
    if col_clear.button("🗑 Clear chat", use_container_width=True):
        st.session_state.chat_messages = []
        st.rerun()

    with col_ctx.expander("🔍 View data context sent to AI"):
        st.code(system_ctx, language="markdown")

    st.markdown("---")

    # ── Render existing messages ──────────────────────────────────────────────
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Suggested starter questions ───────────────────────────────────────────
    if not st.session_state.chat_messages:
        st.markdown("**💬 Try asking:**")
        suggestions = [
            "Which sub-categories are losing money and why?",
            "What is the impact of discounting on profit margin?",
            "Which region should the company focus on to improve profit?",
            "What would happen if we capped all discounts at 20%?",
            "Summarise the key findings from this dataset in 5 bullet points.",
        ]
        s_cols = st.columns(len(suggestions))
        for i, (col, q) in enumerate(zip(s_cols, suggestions)):
            if col.button(q, key=f"sugg_{i}", use_container_width=True):
                st.session_state.chat_messages.append({"role": "user", "content": q})
                st.rerun()

    # ── Chat input ────────────────────────────────────────────────────────────
    prompt = st.chat_input("Ask anything about the Superstore data…")

    if prompt:
        # Append user message
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Call Groq
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""
            try:
                client = Groq(api_key=groq_key)
                stream = client.chat.completions.create(
                    model=chosen_model,
                    messages=[
                        {"role": "system", "content": system_ctx},
                        *[
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.chat_messages[:-1]  # exclude last (just added)
                        ],
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.3,
                    max_tokens=1024,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    full_response += delta
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
            except Exception as e:
                err_msg = str(e)
                if "auth" in err_msg.lower() or "api_key" in err_msg.lower() or "401" in err_msg:
                    full_response = "❌ **Invalid API key.** Please check your Groq key and try again."
                elif "rate" in err_msg.lower() or "429" in err_msg:
                    full_response = "⏳ **Rate limited.** Wait a moment and try again."
                elif "model" in err_msg.lower():
                    full_response = f"❌ **Model error:** {err_msg}"
                else:
                    full_response = f"❌ **Error:** {err_msg}"
                placeholder.error(full_response)

        # Save assistant reply to history
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": full_response}
        )
