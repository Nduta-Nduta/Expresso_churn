
# Expresso Churn 

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# 1. Load dataset safely
df = pd.read_csv(
    "Expresso_churn_dataset.csv",
    engine="python",      
    on_bad_lines="skip"   
)
df.columns = df.columns.str.strip().str.upper()
print(f"✅ Dataset loaded: {df.shape}")

# 2. Data cleaning
df.drop_duplicates(inplace=True)
df.ffill(inplace=True)

# 3. Optional: use smaller sample for fast training
df_sample = df.sample(frac=0.1, random_state=42)  
print("Using sample for training:", df_sample.shape)

# 4. Encode categorical columns and save encoders
cat_cols = df_sample.select_dtypes(include=['object']).columns
os.makedirs("encoders", exist_ok=True)

for col in cat_cols:
    le = LabelEncoder()
    df_sample[col] = le.fit_transform(df_sample[col].astype(str))
    joblib.dump(le, f"encoders/{col}_le.pkl")

print("Categorical columns encoded:", list(cat_cols))

# 5. Split features and target
target_col = "REVENUE"
X = df_sample.drop(target_col, axis=1)
y = df_sample[target_col]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 7. Train RandomForest regressor
model = RandomForestRegressor(
    n_estimators=30,  
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# 8. Evaluate model
y_pred = model.predict(X_test)
print("\n✅ Model Evaluation:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 score:", r2_score(y_test, y_pred))

# 9. Save model and scaler for Streamlit
joblib.dump(model, "expresso_churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\n✅ Model, scaler, and encoders saved.")






