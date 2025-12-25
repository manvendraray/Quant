import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
import numpy as np

# 1. Load data
oil = pd.read_csv("Nat_Gas.csv")

# 2. Make sure Dates is datetime and sorted
oil["Dates"] = pd.to_datetime(oil["Dates"])
oil = oil.sort_values("Dates")

# 3. Use Dates as the index (so we can work with time)
oil = oil.set_index("Dates")

# Keep a copy of the original monthly data (before extrapolation)
oil_orig = oil.copy()
last_orig_date = oil_orig.index.max().date()

# -------------------------------------------------------------------
# EXTRAPOLATION: Seasonal + trend (using YoY geometric mean)
# -------------------------------------------------------------------

# Compute YoY ratios: P_t / P_{t-12}
oil["Price_lag_12m"] = oil["Prices"].shift(12)      # price 12 months earlier
oil["YoY_ratio"] = oil["Prices"] / oil["Price_lag_12m"]

# Keep only rows where YoY can be computed (i.e., we have a 12-month lag)
yoy = oil[["Prices", "Price_lag_12m", "YoY_ratio"]].dropna()
print("YoY ratios (debug):")
print(yoy)

# 1) Compute a global annual growth factor g from YoY ratios (geometric mean)
log_yoy = np.log(yoy["YoY_ratio"])
g = np.exp(log_yoy.mean())

print(
    f"\nEstimated annual growth factor g = {g:.4f} "
    f"(~{(g - 1) * 100:.2f}% per year)\n"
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
print("Extended monthly series (tail):")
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

METHOD_LABELS = {
    "linear":  "Linear (time)",
    "nearest": "Nearest",
    "ffill":   "Forward-fill",
    "cubic":   "Cubic spline",
}

# -------------------------------------------------------------------
# PLOTTING
# -------------------------------------------------------------------

def get_graph(method="linear", show_all=False):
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

    if show_all:
        # Plot all interpolation curves
        for m_name, df in DAILY_METHODS.items():
            ax.plot(df.index, df["Prices"], label=METHOD_LABELS[m_name])
    else:
        # Plot only the chosen method
        method = method.lower()
        if method not in DAILY_METHODS:
            raise ValueError(f"Unknown method '{method}' for plotting.")
        df = DAILY_METHODS[method]
        ax.plot(df.index, df["Prices"], label=f"{METHOD_LABELS[method]} (daily)")

    # X-axis ticks on monthly dates
    ax.set_xticks(oil.index)
    ax.set_xticklabels(oil.index.strftime("%b %Y"), rotation=45, ha="right")

    ax.set_xlabel("Date")
    ax.set_ylabel("Natural Gas Price")
    ax.set_title("Natural Gas Prices: Original + Extrapolated")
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
    return float(price), date.date()

# -------------------------------------------------------------------
# USER INTERACTION
# -------------------------------------------------------------------

print(f"\nDate range available: {start_date} to {end_date}")
user_date_str = input("Enter a date (YYYY-MM-DD): ")

print("Available interpolation methods: linear, nearest, ffill, cubic")
interp_choice = input("Choose interpolation method for value (default = linear): ").strip().lower()
if interp_choice == "":
    interp_choice = "linear"

try:
    value, date_obj = get_price(user_date_str, method=interp_choice)

    # Internal vs external (historical vs extrapolated)
    if date_obj <= last_orig_date:
        region = "HISTORICAL RANGE (interpolation inside known data)"
    else:
        region = "EXTRAPOLATED FUTURE (beyond last observed month)"

    print(
        f"\nEstimated price on {date_obj} using '{interp_choice}' "
        f"({METHOD_LABELS[interp_choice]}): {value:.4f}"
    )
    print(f"Location of this date: {region}\n")

except ValueError as e:
    print(f"Error: {e}")
else:
    # Ask about graph only if price lookup was successful
    see_graph = input(
        "Do you want to see a graph? (Y or N): "
    ).strip().lower()

    if see_graph == "y":
        mode = input(
            "Show a single method or all overlapped? "
            "(type 'single' or 'all', default = single): "
        ).strip().lower()
        if mode == "" or mode == "single":
            # Ask which method for graph; default to the one used above
            graph_method = input(
                f"Which method to plot? "
                f"(linear / nearest / ffill / cubic, default = {interp_choice}): "
            ).strip().lower()
            if graph_method == "":
                graph_method = interp_choice
            get_graph(method=graph_method, show_all=False)
        else:
            # Show all overlapped
            get_graph(show_all=True)
    else:
        print("Graph not displayed.")



#TASK 2

import pandas as pd

def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_volume,
    withdrawal_volume,
    injection_rate,
    withdrawal_rate,
    max_storage,
    storage_cost_per_month,
):
    inventory = 0
    buy_cost = 0
    sell_revenue = 0

    # -----------------------
    # INJECTION (BUY GAS)
    # -----------------------
    for d in injection_dates:
        price, _ = get_price(d)

        # Respect rate & capacity
        injected = min(injection_volume, injection_rate, max_storage - inventory)

        inventory += injected
        buy_cost += injected * price

    # -----------------------
    # WITHDRAWAL (SELL GAS)
    # -----------------------
    for d in withdrawal_dates:
        price, _ = get_price(d)

        # Respect rate & available inventory
        withdrawn = min(withdrawal_volume, withdrawal_rate, inventory)

        inventory -= withdrawn
        sell_revenue += withdrawn * price

    # -----------------------
    # STORAGE COST
    # -----------------------
    num_months = (
        (max(withdrawal_dates) - min(injection_dates)).days // 30
    )

    total_storage_cost = num_months * storage_cost_per_month

    # -----------------------
    # CONTRACT VALUE
    # -----------------------
    contract_value = sell_revenue - buy_cost - total_storage_cost

    return contract_value


# ---------------------------
# Injection dates
# ---------------------------
injection_dates = []
num_inj = int(input("How many injection dates? "))

for i in range(num_inj):
    date_str = input(f"Enter injection date {i+1} (YYYY-MM-DD): ")
    injection_dates.append(pd.to_datetime(date_str))


# ---------------------------
# Withdrawal dates
# ---------------------------
withdrawal_dates = []
num_wd = int(input("How many withdrawal dates? "))

for i in range(num_wd):
    date_str = input(f"Enter withdrawal date {i+1} (YYYY-MM-DD): ")
    withdrawal_dates.append(pd.to_datetime(date_str))


# ---------------------------
# Volumes & limits
# ---------------------------
injection_volume = float(input("Injection volume per date: "))
withdrawal_volume = float(input("Withdrawal volume per date: "))

injection_rate = float(input("Max injection rate per date: "))
withdrawal_rate = float(input("Max withdrawal rate per date: "))

max_storage = float(input("Maximum storage capacity: "))


# ---------------------------
# Storage cost
# ---------------------------
storage_cost_per_month = float(
    input("Fixed storage cost per month: ")
)


# ---------------------------
# Compute value
# ---------------------------
value = price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_volume,
    withdrawal_volume,
    injection_rate,
    withdrawal_rate,
    max_storage,
    storage_cost_per_month,
)

print("\nContract Value:", value)