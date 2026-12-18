# 🛒 Superstore: Where Is the Company Losing Money?

> **MCA Data Analytics Project — St. Aloysius College**  
> Student: Savin Monteiro · Roll No. 26250189 · 1st Year MCA · 19/12/2026

An end-to-end exploratory data analysis (EDA) of the **Sample Superstore** dataset built as an interactive Streamlit dashboard. The project answers one central question:

> *Which products, regions, and discount levels make — or lose — money?*

---

## 📸 App Preview

| Tab | What you'll see |
|---|---|
| 🏠 Executive KPIs | Sales, profit, margin, orders KPI cards + trend charts |
| 🗂 Data Table | Searchable, filterable full data view + column dictionary |
| 📋 Profile | `df.info()`, missing values, column classification, duplicate check |
| 📈 Distribution | Histogram + box plot for every numeric column, centre & spread table |
| 📐 Statistics | ANOVA, t-test, regression, confidence intervals |
| 🔗 Correlation | Pearson/Spearman heatmaps, pair plot, crosstab |
| 📊 Visualisation | Story charts — sub-category profit, trends, small multiples |
| 🗺 Region Drill-down | Per-region profit by state and sub-category |
| 🎚 Discount Simulator | OLS-powered "what if we cap discounts?" simulator |
| 💡 Insights | Discount bands vs profit margin analysis + 5 ranked key findings |
| 🤖 AI Analysis | Chat with Llama / Mixtral via Groq — answers grounded in live data |

---

## 🗂 Project Structure

```
.
├── app.py                      # Streamlit dashboard (11 tabs)
├── superstore_report.html      # Standalone static HTML report
├── Sample - Superstore.csv     # Raw dataset (source: Kaggle)
├── superstore_clean.parquet    # Cleaned/cached dataset
├── analysis.py                 # EDA scripts
├── analysis_result.json
├── cleaning.py                 # Data cleaning pipeline
├── cleaning_result.json
├── correlation.py              # Correlation analysis
├── correlation_result.json
├── data_quality.py             # Data quality checks
├── data_quality_result.json
├── distribution.py             # Distribution analysis
├── distribution_result.json
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — Sample Superstore Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) |
| **Rows** | 9,994 |
| **Columns** | 21 |
| **Period** | January 2014 – December 2017 |
| **Geography** | United States (49 states, 531 cities) |
| **Granularity** | One row = one product line-item within a customer order |

### Columns at a glance

| Column | Type | Classification |
|---|---|---|
| Row ID | int | 🔑 ID (primary key) |
| Order ID | str | 🔑 ID (order groups) |
| Order Date | datetime | 📅 Datetime |
| Ship Date | datetime | 📅 Datetime |
| Ship Mode | str | 📶 Ordinal |
| Customer ID / Name | str | 🔑 ID / 📝 Free text |
| Segment | str | 🏷 Categorical nominal |
| Country / City / State / Region | str | 🏷 Categorical nominal |
| Postal Code | str | 🔑 ID (geo code) |
| Product ID / Name | str | 🔑 ID / 📝 Free text |
| Category / Sub-Category | str | 🏷 Categorical nominal |
| Sales | float | 📈 Numeric continuous |
| Quantity | int | 🔢 Numeric discrete |
| Discount | float | 📈 Numeric continuous |
| Profit | float | 📈 Numeric continuous |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/superstore-analysis.git
cd superstore-analysis
```

### 2. Create and activate a virtual environment *(recommended)*

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** in your browser.

> **Tip:** The app auto-loads `superstore_clean.parquet` if present (faster). If you delete it, it falls back to reading and cleaning `Sample - Superstore.csv` automatically.

---

## 📦 Requirements

```
pandas>=2.0
numpy>=1.24
scipy>=1.10
scikit-learn>=1.3
plotly>=5.15
streamlit>=1.28
pyarrow>=12.0
openpyxl>=3.1
nbformat>=5.9
groq>=0.9.0
```

All free and open-source. Python **3.9+** required.

---

## 🔧 Sidebar Filters

Every tab in the app respects the same sidebar filters. Changes propagate instantly across all 11 tabs.

| Filter | Options |
|---|---|
| 📅 Year | 2014, 2015, 2016, 2017 |
| 🗺 Region | East, West, Central, South |
| 📦 Category | Furniture, Office Supplies, Technology |
| 👥 Segment | Consumer, Corporate, Home Office |
| 🏷 Discount Band | No Discount, 1–20%, 21–40%, >40% |

The **↺ Reset all filters** button restores all selections to default in one click. A live **Active Filter Summary** badge shows the row count, filtered sales, profit, and margin at all times.

---

## 💡 Key Findings

| # | Finding | Evidence |
|---|---|---|
| 1 | 🪑 **Tables** is the biggest money-loser | Total profit = **−$17,725** |
| 2 | 💸 **Discounts above 20%** reliably destroy profit | Spearman r = −0.54; avg profit at >40% discount = **−$299** |
| 3 | 💻 **Technology** is the profit engine | Copiers: **+$55,618** · Phones: **+$44,516** |
| 4 | 🗺 **Central region underperforms** | Profit $39,706 vs West $108,418 |
| 5 | 📅 **Q4 sales spike** without margin gains | Nov–Dec sales ~40% above average; margins flat |

### Discount Band Analysis

| Discount Band | Orders | Avg Profit | Margin % | Loss Rate |
|---|---|---|---|---|
| 0% | 4,798 | +$66.90 | +29.5% | 0% |
| 11–20% | 3,709 | +$24.74 | +11.6% | 14% |
| 21–30% | 227 | −$45.68 | −10.1% | 92% |
| 41–50% | 77 | −$298.70 | −35.7% | **100%** |
| 71–80% | 300 | −$101.80 | −180% | **100%** |

---

## 🤖 AI Analysis Tab

The **🤖 AI Analysis** tab lets you chat with an LLM that is grounded in your filtered dataset.

### How to use

1. Get a **free** Groq API key at [console.groq.com](https://console.groq.com) *(no credit card required)*
2. Open the **🤖 AI Analysis** tab
3. Paste your key into the password field
4. Pick a model and start asking questions

### Available models

| Model | Best for |
|---|---|
| `llama-3.3-70b-versatile` | Best quality answers (default) |
| `llama-3.1-8b-instant` | Fastest responses |
| `mixtral-8x7b-32768` | Long detailed analyses |
| `gemma2-9b-it` | Alternative lightweight option |

### What the AI knows

The system prompt is built **live** from your currently filtered `df` and includes:

- KPI snapshot (Sales, Profit, Margin, Avg Discount)
- Profit by Category, Region, Segment
- Top 5 & Bottom 5 sub-categories by profit
- Profit by all discount bands
- Numeric column ranges
- The 5 established key findings as ground truth

Your API key is never persisted — it lives only in the browser session.

---

## 📈 Static HTML Report

`superstore_report.html` is a fully self-contained static report (no server needed) that includes all charts, the discount bands analysis, centre & spread statistics table, and the right-panel with student/project details. Open it directly in any browser.

---

## 🧪 Statistical Methods Used

| Method | Purpose |
|---|---|
| Descriptive statistics | Mean, median, mode, SD, IQR, skewness, kurtosis |
| IQR outlier detection | Flag extreme values per numeric column |
| Pearson & Spearman correlation | Measure linear and monotonic relationships |
| One-way ANOVA | Test if profit margin differs across regions |
| Welch's t-test | Compare profit: discounted vs full-price orders |
| Cohen's d | Effect size for the t-test |
| OLS regression | `Profit ~ Sales + Discount + Category` (R² and coefficients) |
| Bootstrap CI | 95% confidence interval for median profit margin |
| Chi-square + Cramér's V | Test independence of Category × Region |

---

## 📌 Recommendations

**1 — Cap discounts at 20%**  
Orders with >20% discount have a 90%+ loss rate. A hard company-wide cap could recover an estimated **$135K in annual profit**.

**2 — Reallocate shelf space from Tables → Copiers**  
Tables lose $17K/year. Copiers earn $56K. Shift marketing and stock allocation accordingly.

---

## 🙋 Author

<img src="savin.jpg" alt="Savin Monteiro" width="140" style="border-radius:8px"/>

| | |
|---|---|
| **Name** | Savin Monteiro |
| **Roll No.** | 26250189 |
| **Programme** | MCA — 1st Year |
| **College** | St. Aloysius College |
| **Date** | 19/12/2026 |

---

## 📄 License

This project is submitted as an academic assignment. The dataset is sourced from Kaggle under its original license. Code is free to use for educational purposes.
