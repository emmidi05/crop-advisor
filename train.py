# train.py - trains a crop recommendation model

# 1. Import the tools (libraries) we need
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 2. Load the dataset (the CSV must be in the same folder as this file)
data = pd.read_csv("Crop_recommendation.csv")
print("First 5 rows of the data:")
print(data.head())

# 3. Split into inputs (X) and the answer we want to predict (y)
features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X = data[features]
y = data["label"]

# 4. Keep 80% of rows for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create and train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Check how accurate it is on data it has not seen
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# 7. Try one sample farm
sample = pd.DataFrame([[90, 42, 43, 21, 82, 6.5, 203]], columns=features)
print("Recommended crop for sample:", model.predict(sample)[0])

# 8. Save the trained model so the web app can use it tomorrow
joblib.dump(model, "crop_model.pkl")
print("Model saved as crop_model.pkl")
