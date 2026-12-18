import pandas as pd
import numpy as np
import json

df = pd.read_csv('Sample - Superstore.csv', encoding='latin1')
df.columns = df.columns.str.strip()
df['Product Name'] = df['Product Name'].str.strip()

NUM_COLS = ['Sales', 'Quantity', 'Discount', 'Profit']

result = {}

for col in NUM_COLS:
    s = df[col].dropna()

    # ── STATS ─────────────────────────────────────────────────────────────────
    stats = {
        "count":  int(len(s)),
        "mean":   round(float(s.mean()), 2),
        "median": round(float(s.median()), 2),
        "std":    round(float(s.std()), 2),
        "min":    round(float(s.min()), 2),
        "max":    round(float(s.max()), 2),
        "q1":     round(float(s.quantile(.25)), 2),
        "q3":     round(float(s.quantile(.75)), 2),
        "skew":   round(float(s.skew()), 2),
        "kurt":   round(float(s.kurtosis()), 2),
    }
    stats["iqr"] = round(stats["q3"] - stats["q1"], 2)

    # outlier fence (Tukey)
    lo = stats["q1"] - 1.5 * stats["iqr"]
    hi = stats["q3"] + 1.5 * stats["iqr"]
    stats["outliers_low"]  = int((s < lo).sum())
    stats["outliers_high"] = int((s > hi).sum())
    stats["outlier_total"] = stats["outliers_low"] + stats["outliers_high"]

    # ── HISTOGRAM ─────────────────────────────────────────────────────────────
    # smart bin count based on column
    if col == 'Quantity':
        bins = range(1, int(s.max()) + 2)
        counts, edges = np.histogram(s, bins=list(bins))
        bin_labels = [str(int(b)) for b in list(bins)[:-1]]
    elif col == 'Discount':
        bins = np.arange(0, 0.85, 0.05)
        counts, edges = np.histogram(s, bins=bins)
        bin_labels = [f"{round(e,2):.0%}" for e in edges[:-1]]
    else:
        counts, edges = np.histogram(s, bins=20)
        bin_labels = [f"{round(e,0):.0f}" for e in edges[:-1]]

    hist = {
        "labels": bin_labels,
        "counts": [int(c) for c in counts],
        "edges":  [round(float(e), 4) for e in edges],
    }

    # ── BOX PLOT DATA ─────────────────────────────────────────────────────────
    # ECharts boxplot format: [min_whisker, Q1, median, Q3, max_whisker]
    whisker_lo = max(float(lo), float(s.min()))
    whisker_hi = min(float(hi), float(s.max()))
    box = {
        "box":      [round(whisker_lo,2), stats["q1"], stats["median"], stats["q3"], round(whisker_hi,2)],
        "outliers_hi": [round(float(v),2) for v in s[s > hi].tolist()],
        "outliers_lo": [round(float(v),2) for v in s[s < lo].tolist()],
    }

    # ── DISTRIBUTION TYPE guess ───────────────────────────────────────────────
    sk = stats["skew"]
    if abs(sk) < 0.5:
        dist_type = "Approximately Normal"
        dist_color = "green"
    elif sk > 2:
        dist_type = "Highly Right-Skewed"
        dist_color = "red"
    elif sk > 0.5:
        dist_type = "Right-Skewed (Positive)"
        dist_color = "amber"
    elif sk < -2:
        dist_type = "Highly Left-Skewed"
        dist_color = "red"
    else:
        dist_type = "Left-Skewed (Negative)"
        dist_color = "amber"

    result[col] = {
        "stats":     stats,
        "hist":      hist,
        "box":       box,
        "dist_type": dist_type,
        "dist_color": dist_color,
    }

with open('distribution_result.json', 'w') as f:
    json.dump(result, f, indent=2)

# Print a summary
for col, d in result.items():
    s = d["stats"]
    print(f"\n{'='*50}")
    print(f"{col}")
    print(f"  mean={s['mean']}, median={s['median']}, std={s['std']}")
    print(f"  min={s['min']}, max={s['max']}")
    print(f"  Q1={s['q1']}, Q3={s['q3']}, IQR={s['iqr']}")
    print(f"  skew={s['skew']}, kurt={s['kurt']}")
    print(f"  outliers: lo={s['outliers_low']}, hi={s['outliers_high']}, total={s['outlier_total']}")
    print(f"  dist: {d['dist_type']}")
    print(f"  box: {d['box']['box']}")
    print(f"  hist bins: {d['hist']['labels'][:5]} ...")
