import pandas as pd
import numpy as np
import joblib
import os
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# =====================================================
# CONFIGURATION
# =====================================================

CONTAMINATION_RATE = 0.01

# =====================================================
# LOAD MODEL & DATA
# =====================================================

print("1. Loading Model and Data...")

model = joblib.load(
    r'G:\GreenMind\models\xgboost_model.pkl'
)

features = joblib.load(
    r'G:\GreenMind\models\feature_names.pkl'
)

test_df = pd.read_csv(
    r'G:\GreenMind\data\model__test.csv'
)

test_df['date_time'] = pd.to_datetime(
    test_df['date_time']
)

# =====================================================
# FORECAST BASELINE
# =====================================================

print("2. Generating Forecast Baseline...")

X_test = test_df[features].astype(np.float32)

test_df['predicted_energy'] = (
    model.predict(X_test)
)

# =====================================================
# RESIDUAL DETECTOR
# =====================================================

print("3. Residual-Based Detection...")

test_df['error_kwh'] = np.abs(
    test_df['energy_kwh']
    -
    test_df['predicted_energy']
)

test_df['error_percent'] = (
    test_df['error_kwh']
    /
    np.maximum(
        test_df['predicted_energy'],
        1
    )
) * 100

# =====================================================
# DYNAMIC THRESHOLD
# =====================================================

print("4. Dynamic Threshold Calculation...")

error_mean = (
    test_df['error_percent']
    .mean()
)

error_std = (
    test_df['error_percent']
    .std()
)

dynamic_threshold = (
    error_mean
    +
    (3 * error_std)
)

print(
    f"Dynamic Threshold = "
    f"{dynamic_threshold:.2f}%"
)

test_df['residual_anomaly'] = (
    test_df['error_percent']
    >
    dynamic_threshold
)

# =====================================================
# ISOLATION FOREST
# =====================================================

print("5. Isolation Forest Detection...")

iso = IsolationForest(
    contamination=CONTAMINATION_RATE,
    random_state=42
)

iso.fit(X_test)

test_df['iso_prediction'] = (
    iso.predict(X_test)
)

test_df['iso_anomaly'] = (
    test_df['iso_prediction']
    == -1
)

# =====================================================
# HYBRID DETECTOR
# =====================================================

print("6. Hybrid Detection...")

test_df['is_anomaly'] = (
    test_df['residual_anomaly']
    &
    test_df['iso_anomaly']
)

# =====================================================
# DETECTOR STATISTICS
# =====================================================

residual_count = (
    test_df['residual_anomaly']
    .sum()
)

iso_count = (
    test_df['iso_anomaly']
    .sum()
)

hybrid_count = (
    test_df['is_anomaly']
    .sum()
)

print("\nDetector Statistics")
print("-" * 40)
print(f"Residual Detector : {residual_count}")
print(f"Isolation Forest  : {iso_count}")
print(f"Hybrid Detector   : {hybrid_count}")
print("-" * 40)

# =====================================================
# SEVERITY CLASSIFICATION
# =====================================================

print("7. Assigning Severity Levels...")


def classify_severity(error):

    if error >= 50:
        return "Critical"

    elif error >= 30:
        return "High"

    elif error >= 20:
        return "Medium"

    else:
        return "Normal"


test_df['severity'] = (
    test_df['error_percent']
    .apply(classify_severity)
)

# =====================================================
# OUTPUT FOLDER
# =====================================================

print("8. Creating Output Directory...")

output_dir = (
    r'G:\GreenMind\results'
)

os.makedirs(
    output_dir,
    exist_ok=True
)

# =====================================================
# AUDIT REPORT
# =====================================================

print("9. Saving Audit Report...")

anomalies_df = test_df[
    test_df['is_anomaly']
].copy()

anomalies_df = anomalies_df.sort_values(
    'error_percent',
    ascending=False
)

report_columns = [
    'building_num',
    'date_time',
    'energy_kwh',
    'predicted_energy',
    'error_percent',
    'severity'
]

anomalies_df[
    report_columns
].to_csv(
    os.path.join(
        output_dir,
        "anomaly_audit_report.csv"
    ),
    index=False
)

print("Audit report saved.")

# =====================================================
# SUMMARY REPORT
# =====================================================

print("10. Saving Summary Report...")

critical_count = (
    anomalies_df['severity']
    .eq("Critical")
    .sum()
)

high_count = (
    anomalies_df['severity']
    .eq("High")
    .sum()
)

medium_count = (
    anomalies_df['severity']
    .eq("Medium")
    .sum()
)

with open(
    os.path.join(
        output_dir,
        "anomaly_summary.txt"
    ),
    "w"
) as f:

    f.write(
        "GREENMIND ANOMALY REPORT\n"
    )

    f.write(
        "=" * 50 + "\n\n"
    )

    f.write(
        f"Total Records Analyzed: "
        f"{len(test_df):,}\n"
    )

    f.write(
        f"Total Anomalies Detected: "
        f"{hybrid_count}\n\n"
    )

    f.write(
        f"Dynamic Threshold: "
        f"{dynamic_threshold:.2f}%\n\n"
    )

    f.write(
        f"Residual Detector Alerts: "
        f"{residual_count}\n"
    )

    f.write(
        f"Isolation Forest Alerts: "
        f"{iso_count}\n"
    )

    f.write(
        f"Hybrid Alerts: "
        f"{hybrid_count}\n\n"
    )

    f.write(
        f"Critical: {critical_count}\n"
    )

    f.write(
        f"High: {high_count}\n"
    )

    f.write(
        f"Medium: {medium_count}\n"
    )

print("Summary report saved.")

# =====================================================
# TOP 10 ANOMALIES
# =====================================================

print("\nTop 10 Anomalies")

print(
    anomalies_df[
        [
            'building_num',
            'date_time',
            'error_percent',
            'severity'
        ]
    ].head(10)
)

# =====================================================
# VISUALIZATION
# =====================================================

print("11. Creating Case Study Plot...")

building_id = 1

building_data = test_df[
    test_df['building_num']
    == building_id
]

building_anomalies = building_data[
    building_data['is_anomaly']
]

plt.figure(figsize=(14, 7))

plt.plot(
    building_data['date_time'],
    building_data['energy_kwh'],
    label='Actual Usage'
)

plt.plot(
    building_data['date_time'],
    building_data['predicted_energy'],
    linestyle='--',
    label='Predicted Usage'
)

plt.scatter(
    building_anomalies['date_time'],
    building_anomalies['energy_kwh'],
    s=100,
    label='Detected Anomaly'
)

plt.title(
    f'Hybrid Anomaly Detection - Building {building_id}'
)

plt.xlabel("Time")
plt.ylabel("Energy (kWh)")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        f'building_{building_id}_anomaly_plot.png'
    )
)

plt.close()

print("Case study plot saved.")

# =====================================================
# COMPLETION
# =====================================================

print("\n" + "=" * 60)
print("✅ ANOMALY DETECTION COMPLETE")
print("=" * 60)

print("\nGenerated Files:")

print("1. anomaly_audit_report.csv")
print("2. anomaly_summary.txt")
print(
    f"3. building_{building_id}_anomaly_plot.png"
)