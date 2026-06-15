import pandas as pd
from sklearn.linear_model import LinearRegression

def train_model(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.month
    df['Year'] = df['Date'].dt.year

    X = df[['Month', 'Year']]
    y = df['Sales']

    model = LinearRegression()
    model.fit(X, y)

    return model