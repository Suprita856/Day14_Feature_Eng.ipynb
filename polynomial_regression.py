import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

np.random.seed(0)
X = np.linspace(-5, 5, 20).reshape(-1, 1)
y = 2 * X.flatten()**2 + 3 * X.flatten() + 5 + np.random.randn(20) * 5

lr = LinearRegression()
lr.fit(X, y)
y_pred_linear = lr.predict(X)
r2_linear = r2_score(y, y_pred_linear)

poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

lr_poly = LinearRegression()
lr_poly.fit(X_poly, y)
y_pred_poly = lr_poly.predict(X_poly)
r2_poly = r2_score(y, y_pred_poly)

print(f"Linear Regression R^2 (original feature): {r2_linear:.4f}")
print(f"Linear Regression R^2 (polynomial features): {r2_poly:.4f}")

plt.scatter(X, y, color='black', label='Data')
plt.plot(X, y_pred_linear, color='blue', label='Linear Fit')
plt.plot(X, y_pred_poly, color='red', linestyle='--', label='Polynomial Fit')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear vs Polynomial Regression')
plt.legend()
plt.show()
