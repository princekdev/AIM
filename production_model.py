"""Module 1: Linear Regression for production time."""
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from data import ROOT, load

FEATURES = ["Product Type", "Machine Type", "Workload", "Production Quantity"]
PATH = ROOT / "models" / "production_model.joblib"

def train():
    df = load("production")
    Xtr, Xte, ytr, yte = train_test_split(df[FEATURES], df["Production Time"], test_size=0.2, random_state=42)
    encode = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES[:2])], remainder="passthrough")
    model = Pipeline([("encode", encode), ("reg", LinearRegression())]).fit(Xtr, ytr)  # encoder fits on train only
    pred = model.predict(Xte)
    mse = mean_squared_error(yte, pred)
    bundle = {"model": model, "actual": yte.values, "predicted": pred,
              "metrics": {"MAE": mean_absolute_error(yte, pred), "MSE": mse,
                          "RMSE": np.sqrt(mse), "R²": r2_score(yte, pred)}}
    PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, PATH)
    return bundle

def predict(model, product, machine, workload, qty):
    row = pd.DataFrame([[product, machine, workload, qty]], columns=FEATURES)
    return max(0.0, float(model.predict(row)[0]))
