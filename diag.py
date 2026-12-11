"""Diagnostics: why does the data look like a single flat-ish curve?
Usage: python3 diag.py first_reviews.csv   (uses ALL users; descriptive only, no model fitting)"""
import sys, pandas as pd, numpy as np
df = pd.read_csv(sys.argv[1])
df = df[df.elapsed_days >= 1].copy()
bins = [0,1,2,3,5,8,15,30,60,120,10000]
df['bin'] = pd.cut(df.elapsed_days, bins)
def tab(g, name):
    t = g.groupby('bin', observed=True).recalled.agg(['mean','count'])
    print(f"\nRecall rate by delay -- {name}"); print(t.round(3).to_string())
tab(df, "ALL")
df['learn'] = np.where(df.prior_again > 0, 'had an Again in learning', 'no Again in learning')
for k, g in df.groupby('learn'): tab(g, k)
u = df.groupby('user').recalled.agg(['mean','count'])
print("\nPer-user recall rate (users with >=500 cards): quantiles")
print(u[u['count'] >= 500]['mean'].quantile([0,.1,.25,.5,.75,.9,1]).round(3).to_string())
print("\nShare of cards by delay bin:"); print(df.bin.value_counts(normalize=True).sort_index().round(3).to_string())
