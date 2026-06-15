import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

df = pd.read_csv("sales.csv")

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

X = df[['Month', 'Year']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))

plt.plot(y_test.values, label="Actual")
plt.plot(y_pred, label="Predicted")
plt.legend()
plt.show()
future = pd.DataFrame({'Month':[9], 'Year':[2026]})
print("Future Prediction:", model.predict(future))
