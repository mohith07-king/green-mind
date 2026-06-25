import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os

print("1. Loading datasets...")
train_df = pd.read_csv(r'G:\GreenMind\data\model__train.csv')
val_df = pd.read_csv(r'G:\GreenMind\data\model__val.csv')
test_df = pd.read_csv(r'G:\GreenMind\data\model__test.csv')

features = [
    'building_num',
    'temperature',
    'humidity',
    'wind_speed',
    'precipitation',
    'sunshine_hrs',
    'day_of_week',
    'month',
    'hour',
    'is_weekend',
    'previous_day_energy'
]

target = 'energy_kwh'

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("\n2. Configuring XGBoost...")
try:
    # Attempt to use the RTX 4050 CUDA cores for lightning-fast training
    model = xgb.XGBRegressor(
        tree_method="hist",
        device="cuda",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42
    )
    print("-> Hardware: Using CUDA GPU")
except Exception as e:
    # Fallback to standard CPU if CUDA isn't configured
    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1
    )
    print("-> Hardware: Using CPU Fallback")

print("\n3. Training Model (Watch for Early Stopping)...")
# Pass both train and val sets so we can watch the error rates drop side-by-side
model.fit(
    X_train,
    y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=50  # Prints an update every 50 trees
)

print("\n4. Evaluating Final Performance...")
train_preds = model.predict(X_train)
val_preds = model.predict(X_val)
test_preds = model.predict(X_test)

train_r2 = r2_score(y_train, train_preds)
val_r2 = r2_score(y_val, val_preds)
test_r2 = r2_score(y_test, test_preds)

test_mae = mean_absolute_error(y_test, test_preds)
test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

print("-" * 40)
print(f"Train R²      : {train_r2:.4f}")
print(f"Validation R² : {val_r2:.4f}")
print(f"Test R²       : {test_r2:.4f}")
print(f"Test MAE      : {test_mae:.2f} kWh")
print(f"Test RMSE     : {test_rmse:.2f} kWh")
print("-" * 40)

print("\n5. Calculating Feature Importance...")
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})
importance = importance.sort_values("Importance", ascending=False).reset_index(drop=True)
print(importance)

print("\n6. Saving Model and Assets...")
os.makedirs(r'G:\GreenMind\models', exist_ok=True)

joblib.dump(model, r'G:\GreenMind\models\xgboost_model.pkl')
joblib.dump(features, r'G:\GreenMind\models\feature_names.pkl')

print("✅ Model & Features Saved Successfully!")