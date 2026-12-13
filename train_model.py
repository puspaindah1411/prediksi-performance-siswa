"""Melatih ulang Linear Regression dan menyimpan model_performance_terbaik.pth.
Gunakan jika versi scikit-learn Anda berbeda dari Colab / file .pth tidak bisa dibuka.
Pemakaian: python train_model.py Student_Performance.csv
"""
import pickle
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

csv = sys.argv[1] if len(sys.argv) > 1 else "Student_Performance.csv"
df = pd.read_csv(csv).drop_duplicates()
X, y = df.drop(columns=["Performance Index"]), df["Performance Index"]

num = X.select_dtypes("number").columns.tolist()
cat = X.select_dtypes(exclude="number").columns.tolist()
pre = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
model = Pipeline([("preprocessor", pre), ("model", LinearRegression())])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_tr, y_tr)
print("R2 testing:", model.score(X_te, y_te))

with open("model_performance_terbaik.pth", "wb") as f:
    pickle.dump(model, f)
print("Tersimpan: model_performance_terbaik.pth")
