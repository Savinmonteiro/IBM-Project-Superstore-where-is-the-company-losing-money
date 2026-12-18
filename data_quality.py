import pandas as pd
import json

df = pd.read_csv('Sample - Superstore.csv', encoding='latin1')
df.columns = df.columns.str.strip()

# ── BASIC SHAPE ──────────────────────────────────────────────────────────────
rows_before = len(df)
cols = len(df.columns)

# ── MISSING VALUES ───────────────────────────────────────────────────────────
missing_per_col = df.isnull().sum().to_dict()
total_missing   = int(df.isnull().sum().sum())

# ── DUPLICATES ───────────────────────────────────────────────────────────────
full_dupes = int(df.duplicated().sum())

# ── COLUMN METADATA ──────────────────────────────────────────────────────────
col_meta = []
for col in df.columns:
    dtype     = str(df[col].dtype)
    n_unique  = int(df[col].nunique())
    n_missing = int(df[col].isnull().sum())
    sample    = str(df[col].dropna().iloc[0]) if len(df[col].dropna()) > 0 else ''

    # classify
    if dtype == 'object':
        if n_unique == rows_before:
            kind = 'unique_id'
        elif n_unique <= 20:
            kind = 'categorical'
        else:
            kind = 'text'
    elif 'int' in dtype or 'float' in dtype:
        kind = 'numerical'
    else:
        kind = 'other'

    col_meta.append({
        'name':    col,
        'dtype':   dtype,
        'kind':    kind,
        'unique':  n_unique,
        'missing': n_missing,
        'sample':  sample,
    })

# ── DATA QUALITY CHECKS ───────────────────────────────────────────────────────
issues = []

# 1. Negative quantities
neg_qty = int((df['Quantity'] < 0).sum()) if 'Quantity' in df.columns else 0
if neg_qty > 0:
    issues.append({'check': 'Negative Quantity', 'found': neg_qty, 'action': 'Flagged'})

# 2. Negative sales
neg_sales = int((df['Sales'] < 0).sum()) if 'Sales' in df.columns else 0
if neg_sales > 0:
    issues.append({'check': 'Negative Sales', 'found': neg_sales, 'action': 'Flagged'})

# 3. Discount > 1
bad_disc = int((df['Discount'] > 1).sum()) if 'Discount' in df.columns else 0
if bad_disc > 0:
    issues.append({'check': 'Discount > 100%', 'found': bad_disc, 'action': 'Flagged'})

# 4. Ship date before order date
df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=False)
df['Ship Date']  = pd.to_datetime(df['Ship Date'],  dayfirst=False)
bad_dates = int((df['Ship Date'] < df['Order Date']).sum())
if bad_dates > 0:
    issues.append({'check': 'Ship Date before Order Date', 'found': bad_dates, 'action': 'Flagged'})

# 5. Whitespace in string columns
ws_issues = {}
for col in df.select_dtypes(include='object').columns:
    n = int((df[col] != df[col].str.strip()).sum())
    if n > 0:
        ws_issues[col] = n
if ws_issues:
    issues.append({'check': 'Leading/trailing whitespace', 'found': sum(ws_issues.values()), 'action': 'Stripped on load'})

# 6. Outlier sales (> 3 std)
mean_s = df['Sales'].mean()
std_s  = df['Sales'].std()
outliers_sales = int(((df['Sales'] - mean_s).abs() > 3 * std_s).sum())

# ── SUMMARY ───────────────────────────────────────────────────────────────────
clean_verdict = "✅ Dataset is clean" if (total_missing == 0 and full_dupes == 0 and len(issues) == 0) else "⚠ Minor issues found"

result = {
    'rows_before':    rows_before,
    'cols':           cols,
    'total_missing':  total_missing,
    'full_dupes':     full_dupes,
    'issues':         issues,
    'col_meta':       col_meta,
    'outliers_sales': outliers_sales,
    'mean_sales':     round(mean_s, 2),
    'std_sales':      round(std_s, 2),
    'clean_verdict':  clean_verdict,
}

with open('data_quality_result.json', 'w') as f:
    json.dump(result, f, indent=2)

print(json.dumps(result, indent=2))
