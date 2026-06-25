import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib

# Prevent matplotlib GUI issues on Windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import os

print("1. Loading Model and Assets...")

model = joblib.load(
    r'G:\GreenMind\models\xgboost_model.pkl'
)

features = joblib.load(
    r'G:\GreenMind\models\feature_names.pkl'
)

test_df = pd.read_csv(
    r'G:\GreenMind\data\model__test.csv'
)

print("2. Running Pre-Checks...")

assert len(features) > 0, "Feature list is empty!"
assert len(test_df) > 0, "Test dataset is empty!"

print("✅ Pre-checks passed.")

print("3. Creating SHAP Sample...")

sample_size = min(500, len(test_df))

X_sample = test_df[features].sample(
    n=sample_size,
    random_state=42
)

print(f"Using {sample_size} rows for SHAP analysis")

print("4. Initializing SHAP Explainer...")

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_sample)

assert shap_values.values.shape[0] == len(X_sample)

print("✅ SHAP Smoke Test Passed")

print("5. Creating Output Directory...")

output_dir = r'G:\GreenMind\results'

os.makedirs(output_dir, exist_ok=True)

print("6. Saving SHAP Values...")

joblib.dump(
    shap_values,
    os.path.join(
        output_dir,
        "shap_values.pkl"
    )
)

print("SHAP values saved.")

print("7. Calculating SHAP Feature Importance...")

shap_importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Mean_Abs_SHAP": np.abs(
        shap_values.values
    ).mean(axis=0)
})

shap_importance = shap_importance.sort_values(
    "Mean_Abs_SHAP",
    ascending=False
).reset_index(drop=True)

shap_importance.to_csv(
    os.path.join(
        output_dir,
        "shap_feature_importance.csv"
    ),
    index=False
)

print("Feature importance CSV saved.")

print("8. Generating SHAP Summary Plot...")

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "shap_summary_plot.png"
    ),
    bbox_inches="tight"
)

plt.close()

print("Summary plot saved.")

print("9. Generating SHAP Bar Plot...")

plt.figure(figsize=(10, 6))

shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "shap_bar_plot.png"
    ),
    bbox_inches="tight"
)

plt.close()

print("Bar plot saved.")

print("10. Generating Waterfall Plot...")

shap.plots.waterfall(
    shap_values[0],
    show=False
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "shap_waterfall_plot.png"
    ),
    bbox_inches="tight"
)

plt.close()

print("Waterfall plot saved.")

print("11. Generating Dependence Plot...")

top_feature = shap_importance.iloc[0]["Feature"]

plt.figure(figsize=(10, 6))

shap.dependence_plot(
    top_feature,
    shap_values.values,
    X_sample,
    show=False
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        f"dependence_{top_feature}.png"
    ),
    bbox_inches="tight"
)

plt.close()

print(f"Dependence plot saved for {top_feature}")

print("12. Saving Example Prediction...")

prediction = model.predict(
    X_sample.iloc[[0]]
)[0]

assert prediction > 0

with open(
    os.path.join(
        output_dir,
        "example_prediction.txt"
    ),
    "w"
) as f:

    f.write(
        f"Predicted Energy Consumption: "
        f"{prediction:.2f} kWh\n"
    )

print(
    f"Example Prediction: "
    f"{prediction:.2f} kWh"
)

print("Example prediction saved.")

print("13. Generating Explainability Report...")

with open(
    os.path.join(
        output_dir,
        "explanation_report.txt"
    ),
    "w"
) as f:

    f.write("GREENMIND SHAP EXPLAINABILITY REPORT\n")
    f.write("=" * 50 + "\n\n")

    f.write(
        f"Rows Analyzed: {sample_size}\n\n"
    )

    f.write("Top Features:\n")
    f.write("-" * 20 + "\n")

    for _, row in shap_importance.head(10).iterrows():

        f.write(
            f"{row['Feature']} : "
            f"{row['Mean_Abs_SHAP']:.6f}\n"
        )

print("Explainability report saved.")

print("\nTop 10 SHAP Features:")

print(
    shap_importance.head(10)
)

print("\n" + "=" * 60)
print("✅ SHAP ANALYSIS COMPLETE")
print("=" * 60)

print("\nGenerated Files:")

print("1. shap_values.pkl")
print("2. shap_feature_importance.csv")
print("3. shap_summary_plot.png")
print("4. shap_bar_plot.png")
print("5. shap_waterfall_plot.png")
print(f"6. dependence_{top_feature}.png")
print("7. example_prediction.txt")
print("8. explanation_report.txt")