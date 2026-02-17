import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

data = {
    'Age': [22, 25, 28, 35, 40, 48, 55, 60, 65, 70],
    'Salary': [30000, 40000, 50000, 60000, 75000, 90000, 120000, 150000, 180000, 200000]
}

df = pd.DataFrame(data)

scaler_std = StandardScaler()
df_std = scaler_std.fit_transform(df)
df_std = pd.DataFrame(df_std, columns=df.columns)

scaler_mm = MinMaxScaler()
df_mm = scaler_mm.fit_transform(df)
df_mm = pd.DataFrame(df_mm, columns=df.columns)

plt.figure(figsize=(15,5))

plt.subplot(1,3,1)
plt.hist(df['Salary'], bins=5, color='skyblue', edgecolor='black')
plt.title('Original Salary')

plt.subplot(1,3,2)
plt.hist(df_std['Salary'], bins=5, color='salmon', edgecolor='black')
plt.title('Standardized Salary')

plt.subplot(1,3,3)
plt.hist(df_mm['Salary'], bins=5, color='lightgreen', edgecolor='black')
plt.title('Normalized Salary')

plt.show()

