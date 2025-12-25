import numpy as np
import matplotlib.pyplot as plt

# Given data
x_data = np.array([1, 2, 3, 4])
y_data = np.array([2, 3, 5, 6])

# Given coefficients (from your regression formula)
a = 1.2  # slope
b = 0.5  # intercept

# Calculate the predicted y values using the regression formula
y_pred = a * x_data + b

# Calculate the residuals (errors)
errors = y_data - y_pred

# Square the residuals (errors)
squared_errors = errors ** 2

# Calculate the SSE by summing up the squared errors
SSE = np.sum(squared_errors)

# Plot the original data and the regression line
plt.scatter(x_data, y_data, color='blue', label='Original data')  # scatter plot for original data
plt.plot(x_data, y_pred, color='red', label='Regression line')  # line plot for regression line

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Linear Regression: Line Fit')
plt.legend()
plt.show()

# Output the SSE
print(f"Sum of Squared Errors (SSE): {SSE:.2f}")
