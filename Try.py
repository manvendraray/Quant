import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import numpy as np

# 1. Load data
oil = pd.read_csv("/Users/ray/Desktop/Python/Projects/Quant/Nat_Gas.csv")

# 2. Make sure Dates is datetime and sorted
oil["Dates"] = pd.to_datetime(oil["Dates"])
oil = oil.sort_values("Dates")

# 3. Use Dates as the index (so we can work with time)
oil = oil.set_index("Dates")

# Keep a copy of the original monthly data (before extrapolation)
oil_orig = oil.copy()

# -------------------------------------------------------------------
# EXTRAPOLATION: Seasonal + trend (using YoY geometric mean)
# -------------------------------------------------------------------

# Compute YoY ratios: P_t / P_{t-12}
oil["Price_lag_12m"] = oil["Prices"].shift(12)      # price 12 months earlier
oil["YoY_ratio"] = oil["Prices"] / oil["Price_lag_12m"]

# Keep only rows where YoY can be computed (i.e., we have a 12-month lag)
yoy = oil[["Prices", "Price_lag_12m", "YoY_ratio"]].dropna()
print(yoy)

# 1) Compute a global annual growth factor g from YoY ratios (geometric mean)
log_yoy = np.log(yoy["YoY_ratio"])
g = np.exp(log_yoy.mean())

print(
    f"Estimated annual growth factor g = {g:.4f} "
    f"(~{(g - 1) * 100:.2f}% per year)"
)

# 2) Build 12 future month-end dates (one year beyond last data point)
last_date = oil_orig.index.max()  # e.g. 2024-09-30
future_months = pd.date_range(
    last_date + pd.offsets.MonthEnd(1),  # first future month-end (e.g. 2024-10-31)
    periods=12,
    freq="M"
)

# 3) For each future month, find same month last year (match by year & month)
future_records = []

for d in future_months:
    prev_year = d.year - 1
    prev_month = d.month

    # mask rows where year == prev_year and month == prev_month
    mask = (oil_orig.index.year == prev_year) & (oil_orig.index.month == prev_month)

    if not mask.any():
        print(f"Warning: no previous-year price found for {d.strftime('%Y-%m')}")
        continue  # skip this month if no match

    prev_price = oil_orig.loc[mask, "Prices"].iloc[0]
    future_price = prev_price * g  # seasonal + trend

    future_records.append((d, future_price))

# Put future months into a small DataFrame
future_df = pd.DataFrame(
    {"Prices": [p for (_, p) in future_records]},
    index=[d for (d, _) in future_records],
)


# 4) Extended monthly series: original + future 12 months
oil_extended = pd.concat([oil_orig, future_df]).sort_index()
print(oil_extended.tail(15))  # see last year + extrapolated year

# From here on, use the extended series as "oil"
oil = oil_extended

# -------------------------------------------------------------------
# INTERPOLATIONS (now on extended data)
# -------------------------------------------------------------------

# Create a daily skeleton from extended monthly data
oil_daily = oil.resample("D").asfreq()  # daily index with NaNs between month-ends
daily_index = oil_daily.index

# Pandas-based interpolations
daily_linear  = oil_daily.interpolate(method="time")     # time-based linear
daily_nearest = oil_daily.interpolate(method="nearest")  # nearest neighbour
daily_ffill   = oil_daily.ffill()                        # step / forward-fill

# SciPy cubic spline (smooth curve) based on extended monthly points
x_monthly = (oil.index - oil.index[0]).days.values
y_monthly = oil["Prices"].values

cs = CubicSpline(x_monthly, y_monthly)   # fit spline on monthly points

x_daily = (daily_index - oil.index[0]).days.values
y_cubic = cs(x_daily)

daily_cubic = pd.DataFrame({"Prices": y_cubic}, index=daily_index)

# Collect all methods in a dict
DAILY_METHODS = {
    "linear":  daily_linear,
    "nearest": daily_nearest,
    "ffill":   daily_ffill,
    "cubic":   daily_cubic,
}

# -------------------------------------------------------------------
# PLOTTING
# -------------------------------------------------------------------

def get_graph():
    fig, ax = plt.subplots(figsize=(12, 5))

    # Original monthly points
    ax.plot(
        oil_orig.index,
        oil_orig["Prices"],
        "o",
        label="Original monthly data",
    )

    # Extrapolated monthly points in a different color/marker
    ax.plot(
        future_df.index,
        future_df["Prices"],
        "o-",
        label="Extrapolated monthly data",
    )

    # Interpolated daily curves (optional – comment out if too busy)
    ax.plot(daily_linear.index,  daily_linear["Prices"],  label="Linear (time)")
    ax.plot(daily_nearest.index, daily_nearest["Prices"], label="Nearest")
    ax.plot(daily_ffill.index,   daily_ffill["Prices"],   label="Forward-fill")
    ax.plot(daily_cubic.index,   daily_cubic["Prices"],   label="Cubic spline")

    # X-axis ticks on monthly dates (can be dense, but consistent)
    ax.set_xticks(oil.index)
    ax.set_xticklabels(oil.index.strftime("%b %Y"), rotation=45, ha="right")

    ax.set_xlabel("Date")
    ax.set_ylabel("Natural Gas Price")
    ax.set_title("Natural Gas Prices: Original vs Extrapolated (with Interpolations)")
    ax.legend()

    plt.tight_layout()
    plt.show()

# -------------------------------------------------------------------
# PRICE LOOKUP FUNCTION
# -------------------------------------------------------------------

start_date = daily_linear.index.min().date()
end_date = daily_linear.index.max().date()

def get_price(date_str, method="linear"):
    method = method.lower()
    if method not in DAILY_METHODS:
        raise ValueError(
            f"Unknown interpolation method '{method}'. "
            f"Choose from: {list(DAILY_METHODS.keys())}"
        )

    daily_df = DAILY_METHODS[method]

    # 1) parse date string
    try:
        date = pd.to_datetime(date_str)
    except Exception:
        raise ValueError("Invalid date format. Use YYYY-MM-DD.")

    # 2) range check (now covers the extrapolated horizon too)
    if date < daily_df.index.min() or date > daily_df.index.max():
        raise ValueError(f"Date must be between {start_date} and {end_date}.")

    # 3) lookup
    price = daily_df.loc[date, "Prices"]
    return float(price)

# -------------------------------------------------------------------
# USER INTERACTION
# -------------------------------------------------------------------

user_date = input(
    f"Enter a date (YYYY-MM-DD) between {start_date} and {end_date}: "
)

print("Available interpolation methods: linear, nearest, ffill, cubic")
interp_choice = input("Choose interpolation method (default = linear): ").strip().lower()
if interp_choice == "":
    interp_choice = "linear"

try:
    value = get_price(user_date, method=interp_choice)
    print(f"Estimated price on {user_date} using '{interp_choice}' interpolation: {value}")
except ValueError as e:
    print(f"Error: {e}")

ask = input("Want to see graph of all interpolations (with extrapolated data highlighted)? (Y or N): ")

if ask.strip().lower() == "y":
    get_graph()
else:
    print("Graph not displayed.")
