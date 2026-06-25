import pandas as pd
import numpy as np
import joblib
import os
import random
import matplotlib.pyplot as plt

print("1. Loading AI Model and Test Dataset...")
model = joblib.load(r'G:\GreenMind\models\xgboost_model.pkl')
features = joblib.load(r'G:\GreenMind\models\feature_names.pkl')

# Using your exact test dataset
test_df = pd.read_csv(r'G:\GreenMind\data\model__test.csv')
 
print("2. Formatting dates and generating predictions...")
test_df['date_time'] = pd.to_datetime(test_df['date_time'])

# Feed the test data features into the model to get predictions
X_test = test_df[features]
test_df['predicted_energy'] = model.predict(X_test)

print("3. Selecting 10 Random Buildings for Plotting...")
all_buildings = test_df['building_num'].unique()
sample_buildings = random.sample(list(all_buildings), 10)
print(f"-> Selected Buildings: {sample_buildings}")

# Create an output directory for our results
output_dir = r'G:\GreenMind\results'
os.makedirs(output_dir, exist_ok=True)

print("4. Generating Evaluation Plots (Actual vs Predicted)...")
for b in sample_buildings:
    print(f"   Processing Building {b}...")
    
    # Isolate this building's data and sort chronologically
    b_data = test_df[test_df['building_num'] == b].sort_values('date_time')
    
    # Save a CSV for this specific building
    csv_path = os.path.join(output_dir, f'eval_building_{b}.csv')
    b_data[['building_num', 'date_time', 'energy_kwh', 'predicted_energy']].to_csv(csv_path, index=False)
    
    # --- GENERATE THE PLOT ---
    plt.figure(figsize=(12, 6))
    
    # Plot Actual Energy in solid blue
    plt.plot(b_data['date_time'], b_data['energy_kwh'], label='Actual Energy (Reality)', color='blue', linewidth=2)
    
    # Plot AI's Predicted Energy in dashed orange
    plt.plot(b_data['date_time'], b_data['predicted_energy'], label='AI Prediction', color='orange', linestyle='--', linewidth=2)
    
    # Formatting the chart
    plt.title(f'AI Accuracy Test: Building {b}', fontsize=16)
    plt.xlabel('Date and Time', fontsize=12)
    plt.ylabel('Energy Consumption (kWh)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(output_dir, f'eval_building_{b}_plot.png')
    plt.savefig(plot_path)
    plt.close() # Close memory to prevent RAM issues

print(f"\n✅ SUCCESS! Check the '{output_dir}' folder to see your 10 Evaluation CSVs and Graphs.")