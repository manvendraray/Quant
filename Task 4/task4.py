import numpy as np
import pandas as pd

csv_file = "Task 4/Task 3 and 4_Loan_Data.csv"  
FICO_COL = "fico_score"
DEFAULT_COL = "default"

df = pd.read_csv(csv_file)[[FICO_COL, DEFAULT_COL]].dropna()
df = df.sort_values(FICO_COL).reset_index(drop=True)

fico = df[FICO_COL].values
default = df[DEFAULT_COL].values.astype(float)

N = len(default)
R = 5  

cum_defaults = np.zeros(N + 1)
cum_defaults[1:] = np.cumsum(default)

eps = 1e-10 
cost = np.zeros((N, N))

for i in range(N):
    for j in range(i, N):
        n = j - i + 1
        k = cum_defaults[j + 1] - cum_defaults[i]
        p = k / n

        
        p = np.clip(p, eps, 1 - eps)

        
        cost[i, j] = -(
            k * np.log(p) +
            (n - k) * np.log(1 - p)
        )

dp = np.full((R + 1, N), np.inf)
cut = np.zeros((R + 1, N), dtype=int)

for j in range(N):
    dp[1, j] = cost[0, j]

# Fill DP table
for r in range(2, R + 1):
    for j in range(N):
        for i in range(j):
            val = dp[r - 1, i] + cost[i + 1, j]
            if val < dp[r, j]:
                dp[r, j] = val
                cut[r, j] = i

buckets = []
j = N - 1
r = R

while r > 0:
    i = cut[r, j] if r > 1 else -1
    buckets.append((i + 1, j))
    j = i
    r -= 1

buckets.reverse()


print("\nOPTIMAL FICO BUCKETS (LOG-LIKELIHOOD):\n")

for idx, (start, end) in enumerate(buckets, 1):
    pd_bucket = default[start:end + 1].mean()
    print(
        f"Rating {idx}: "
        f"FICO {fico[start]}–{fico[end]} | "
        f"PD = {pd_bucket:.4f} | "
        f"Count = {end - start + 1}"
    )
