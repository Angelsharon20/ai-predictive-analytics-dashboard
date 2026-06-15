import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
import joblib

def train_arima():
    df = pd.read_csv("data/sales.csv")

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    df.set_index('Date', inplace=True)

    model = ARIMA(df['Sales'], order=(2,1,2))
    model_fit = model.fit()

    joblib.dump(model_fit, "arima_model.pkl")

    return model_fit