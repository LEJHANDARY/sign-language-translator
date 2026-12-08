import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

DATA_FILE = "data.csv"
MODEL_FILE = "model.pkl"

if not os.path.exists(DATA_FILE):
    print("No data.csv found. Collect samples first.")
    exit()

df = pd.read_csv(DATA_FILE)

X = df.drop("label", axis=1)
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

joblib.dump(model, MODEL_FILE)

print(f"Model trained successfully.")
print(f"Accuracy: {acc * 100:.2f}%")
print(f"Saved as {MODEL_FILE}")