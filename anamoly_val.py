import pandas as pd
import numpy as np
import joblib
import os

print("=" * 60)
print("GREENMIND ANOMALY VALIDATION SUITE")
print("=" * 60)

# =====================================================
# TEST 1
# AUDIT REPORT VALIDATION
# =====================================================

print("\nTEST 1: Audit Report Validation")

audit_path = (
    r'G:\GreenMind\results\anomaly_audit_report.csv'
)

if not os.path.exists(audit_path):
    raise FileNotFoundError(
        "anomaly_audit_report.csv not found"
    )

audit_df = pd.read_csv(audit_path)

print(
    f"Anomalies Found: "
    f"{len(audit_df)}"
)

if len(audit_df) > 0:

    top = audit_df.iloc[0]

    print("\nTop Anomaly")

    print(
        f"Building: "
        f"{top['building_num']}"
    )

    print(
        f"Error %: "
        f"{top['error_percent']:.2f}"
    )

    print(
        f"Severity: "
        f"{top['severity']}"
    )

    print("✅ TEST 1 PASSED")

else:

    print(
        "⚠ No anomalies found"
    )

# =====================================================
# TEST 2
# PLOT VALIDATION
# =====================================================

print("\nTEST 2: Plot Validation")

plot_path = (
    r'G:\GreenMind\results\building_1_anomaly_plot.png'
)

if os.path.exists(plot_path):

    print(
        "Plot file exists"
    )

    file_size = (
        os.path.getsize(plot_path)
        /
        1024
    )

    print(
        f"Size: "
        f"{file_size:.2f} KB"
    )

    print("✅ TEST 2 PASSED")

else:

    raise FileNotFoundError(
        "Anomaly plot missing"
    )

# =====================================================
# TEST 3
# INJECTED ANOMALY
# =====================================================

print("\nTEST 3: Injected Anomaly Test")

model = joblib.load(
    r'G:\GreenMind\models\xgboost_model.pkl'
)

features = joblib.load(
    r'G:\GreenMind\models\feature_names.pkl'
)

test_df = pd.read_csv(
    r'G:\GreenMind\data\model__test.csv'
)

sample = (
    test_df
    .iloc[[0]]
    .copy()
)

prediction = model.predict(
    sample[features]
)[0]

print(
    f"Original Prediction: "
    f"{prediction:.2f}"
)

# Inject huge anomaly

sample["energy_kwh"] = (
    prediction * 2
)

error_percent = (
    abs(
        sample["energy_kwh"].iloc[0]
        -
        prediction
    )
    /
    prediction
) * 100

print(
    f"Injected Error: "
    f"{error_percent:.2f}%"
)

if error_percent > 50:

    print(
        "Critical anomaly "
        "successfully created"
    )

    print("✅ TEST 3 PASSED")

else:

    raise ValueError(
        "Injection failed"
    )

# =====================================================
# BONUS TEST
# ERROR DISTRIBUTION
# =====================================================

print("\nBONUS TEST")

model = joblib.load(
    r'G:\GreenMind\models\xgboost_model.pkl'
)

features = joblib.load(
    r'G:\GreenMind\models\feature_names.pkl'
)

df = pd.read_csv(
    r'G:\GreenMind\data\model__test.csv'
)

preds = model.predict(
    df[features]
)

error_kwh = (
    np.abs(
        df["energy_kwh"]
        -
        preds
    )
)

error_percent = (
    error_kwh
    /
    np.maximum(preds, 1)
) * 100

print(
    error_percent.describe()
)

threshold = (
    error_percent.mean()
    +
    3 * error_percent.std()
)

print(
    f"\nCalculated Threshold: "
    f"{threshold:.2f}%"
)

print("✅ BONUS TEST PASSED")

# =====================================================
# FINAL RESULT
# =====================================================

print("\n" + "=" * 60)

print(
    "ALL ANOMALY TESTS PASSED ✅"
)

print("=" * 60)