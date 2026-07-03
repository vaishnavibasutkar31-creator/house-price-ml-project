import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("data/house_prices.csv")

# Drop ID column (VERY IMPORTANT)
df.drop("Property_ID", axis=1, inplace=True)

# Fix column names (safe step)
df.columns = df.columns.str.strip()

# Features & target
X = df.drop("Price", axis=1)
y = df["Price"]

# Feature groups
num_features = ["Area", "Bedrooms", "Bathrooms", "Age"]
cat_features = ["Location", "Property_Type"]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", "passthrough", num_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features)
])

# Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model
with open("models/model.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model saved successfully!")