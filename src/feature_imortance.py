import pandas as pd
import pickle

# Load trained model
model = pickle.load(open("models/model.pkl", "rb"))

# Get feature names after OneHotEncoding
preprocessor = model.named_steps["preprocessor"]

# Numeric features (unchanged)
num_features = ["Area", "Bedrooms", "Bathrooms", "Age"]

# Categorical features (OneHotEncoded)
cat_features = preprocessor.named_transformers_["cat"].get_feature_names_out(
    ["Location", "Property_Type"]
)

# Combine all feature names
all_features = list(num_features) + list(cat_features)

# Get model inside pipeline
rf_model = model.named_steps["model"]

# Feature importance values
importances = rf_model.feature_importances_

# Create DataFrame
feature_importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importances
})

# Sort values
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance_df)