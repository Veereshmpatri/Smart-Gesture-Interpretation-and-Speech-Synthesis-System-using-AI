import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

files = [f for f in os.listdir("data") if f.endswith(".csv")]
dataframes = [pd.read_csv(os.path.join("data", f)) for f in files]
data = pd.concat(dataframes)

X = data.drop('label', axis=1)
y = data['label']

model = RandomForestClassifier()
model.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/gesture_model.pkl")

print("✅ Model trained and saved.")
