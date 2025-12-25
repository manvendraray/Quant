import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

df = pd.read_csv("Nat_Gas.csv", parse_dates=["Dates"])
df = df.sort_values("Dates")

prices = df["Prices"].values
dates = df["Dates"].values

start = dates[0]   # numpy.datetime64
x_days = (dates - start).astype("timedelta64[D]").astype(int)
x = x_days.tolist()
print(x[:10])


x = np.array(x, dtype=float)
y = prices.astype(float)

x_mean=np.mean(x)
y_mean=np.mean(y)

Sxx = np.sum((x - x_mean)**2)
Sxy = np.sum((x - x_mean) * (y - y_mean))


a = Sxy / Sxx
b = y_mean - a * x_mean


plt.scatter(df["Dates"], y, label="Original Prices")
plt.plot(df["Dates"], a*x + b, color="red", label="Trend Line")
plt.xlabel("Date")
plt.ylabel("Price")
plt.title("Linear Trend of Natural Gas Prices")
plt.legend()
plt.show()


def predict_price(target_date):
    target_date = pd.to_datetime(target_date)
    diff = (target_date - pd.to_datetime(start))
    x_target = diff.days          # <-- FIXED HERE
    return a * x_target + b


user=input("What: ")
yyy=predict_price(user)

print(yyy)



