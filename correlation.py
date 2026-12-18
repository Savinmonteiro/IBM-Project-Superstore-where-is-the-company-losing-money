import pandas as pd
import numpy as np
import json

df = pd.read_csv('Sample - Superstore.csv', encoding='latin1')
df.columns = df.columns.str.strip()
df['Product Name'] = df['Product Name'].str.strip()
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=False)
df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=False)

NUM_COLS = ['Sales', 'Quantity', 'Discount', 'Profit']

# ── 1. CORRELATION MATRIX (Pearson) ──────────────────────────────────────────
corr = df[NUM_COLS].corr(method='pearson').round(3)
corr_matrix = {}
for c in NUM_COLS:
    corr_matrix[c] = {r: float(corr.loc[c, r]) for r in NUM_COLS}

# ── 2. SCATTER SAMPLE DATA (500 pts each pair) ───────────────────────────────
pairs = [
    ('Discount', 'Profit'),
    ('Discount', 'Sales'),
    ('Sales',    'Profit'),
    ('Quantity', 'Profit'),
    ('Quantity', 'Sales'),
    ('Quantity', 'Discount'),
]
scatter_pairs = {}
for x_col, y_col in pairs:
    sample = df[[x_col, y_col]].sample(min(500, len(df)), random_state=42)
    key = f"{x_col}_vs_{y_col}"
    scatter_pairs[key] = {
        'x': [round(float(v), 4) for v in sample[x_col].tolist()],
        'y': [round(float(v), 4) for v in sample[y_col].tolist()],
        'r': float(corr.loc[x_col, y_col]),
    }

# ── 3. CATEGORICAL CORRELATIONS (avg profit/sales by category) ───────────────
cat_profit = df.groupby('Category')[['Sales','Profit']].mean().round(2).reset_index()
seg_profit  = df.groupby('Segment')[['Sales','Profit']].mean().round(2).reset_index()
region_p    = df.groupby('Region')[['Sales','Profit']].mean().round(2).reset_index()
ship_p      = df.groupby('Ship Mode')[['Sales','Profit']].mean().round(2).reset_index()

# ── 4. DISCOUNT BINS vs PROFIT ────────────────────────────────────────────────
df['disc_bin'] = pd.cut(df['Discount'],
    bins=[-0.01, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.9],
    labels=['0%','1-10%','11-20%','21-30%','31-40%','41-50%','>50%'])
disc_profit = df.groupby('disc_bin', observed=True)['Profit'].mean().round(2).reset_index()

# ── 5. SALES BINS vs PROFIT ───────────────────────────────────────────────────
df['sales_bin'] = pd.cut(df['Sales'],
    bins=[0, 50, 100, 200, 500, 1000, 5000, 25000],
    labels=['$0-50','$50-100','$100-200','$200-500','$500-1K','$1K-5K','$5K+'])
sales_profit = df.groupby('sales_bin', observed=True)['Profit'].mean().round(2).reset_index()

# ── 6. KEY INSIGHT STATS ──────────────────────────────────────────────────────
# correlation strength labels
def corr_label(r):
    a = abs(r)
    if a < 0.1:   return 'Negligible'
    elif a < 0.3: return 'Weak'
    elif a < 0.5: return 'Moderate'
    elif a < 0.7: return 'Strong'
    else:         return 'Very Strong'

result = {
    'corr_matrix': corr_matrix,
    'scatter_pairs': scatter_pairs,
    'cat_profit': {
        'labels': cat_profit['Category'].tolist(),
        'avg_sales':  cat_profit['Sales'].tolist(),
        'avg_profit': cat_profit['Profit'].tolist(),
    },
    'seg_profit': {
        'labels': seg_profit['Segment'].tolist(),
        'avg_sales':  seg_profit['Sales'].tolist(),
        'avg_profit': seg_profit['Profit'].tolist(),
    },
    'region_p': {
        'labels': region_p['Region'].tolist(),
        'avg_profit': region_p['Profit'].tolist(),
    },
    'disc_profit': {
        'labels': disc_profit['disc_bin'].tolist(),
        'avg_profit': disc_profit['Profit'].tolist(),
    },
    'sales_profit': {
        'labels': sales_profit['sales_bin'].tolist(),
        'avg_profit': sales_profit['Profit'].tolist(),
    },
    'key_pairs': [
        {
            'x': x, 'y': y,
            'r': float(corr.loc[x, y]),
            'strength': corr_label(corr.loc[x, y]),
            'direction': 'Positive' if corr.loc[x, y] > 0 else 'Negative',
        }
        for x, y in pairs
    ],
}

with open('correlation_result.json', 'w') as f:
    json.dump(result, f, indent=2)

# Print summary
print("CORRELATION MATRIX:")
print(corr.to_string())
print("\nKEY PAIRS:")
for kp in result['key_pairs']:
    print(f"  {kp['x']} vs {kp['y']}: r={kp['r']:.3f} ({kp['strength']} {kp['direction']})")
print("\nDISCOUNT BINS vs AVG PROFIT:")
for i, row in disc_profit.iterrows():
    print(f"  {row['disc_bin']}: avg profit = ${row['Profit']}")
print("\nSALES BINS vs AVG PROFIT:")
for i, row in sales_profit.iterrows():
    print(f"  {row['sales_bin']}: avg profit = ${row['Profit']}")
