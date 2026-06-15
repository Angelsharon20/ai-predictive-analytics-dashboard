import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/sales.csv")

df['Date'] = pd.to_datetime(df['Date'])
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

X = df[['Month', 'Year']]
y = df['Sales']

model = LinearRegression()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained and saved successfully")