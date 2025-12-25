import pandas as pd
#TASK 2

injection_date = []
num_dates = int(input("How many dates do you want to enter? "))

for i in range(num_dates):
    date_str = input(f"Enter date {i+1} (YYYY-MM-DD): ")
    injection_date.append(pd.to_datetime(date_str))

df1 = pd.DataFrame({'dates': injection_date})
print(df1)


withdrawal_date = []
num_dates = int(input("How many dates do you want to enter? "))

for i in range(num_dates):
    date_str = input(f"Enter date {i+1} (YYYY-MM-DD): ")
    withdrawal_date.append(pd.to_datetime(date_str))

df2 = pd.DataFrame({'dates': withdrawal_date})
print(df2)

for i in df1['dates']:
        print(i)
