import os
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

# 1. Initialize the Web App Server
# We use standard Flask convention here, which maps perfectly to web setups
app = Flask(__name__, template_folder='templates')

# 2. Load the Pre-Trained ISRO ML Weights on Boot
MODEL_PATH = "isro_crop_models.pkl"
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as f:
        models_bundle = pickle.load(f)
    print("🚀 ML Models loaded successfully from pickle file!")
else:
    print("❌ ERROR: 'isro_crop_models.pkl' not found in this folder!")
    models_bundle = None

# 3. Re-include the exact Pipeline Logic we verified in Colab
def run_isro_prediction(features):
    # Level 1 Mask Evaluation
    l1_pred = models_bundle["model_l1"].predict([[features['Sep_NDVI']]])[0]
    if l1_pred == 'Non-Vegetation':
        return "Barren Land / Urban", "N/A", 0.1, "Normal", "No Action Needed (Non-Agri)", "0 mm", 0

    # Level 2 Seasonal Evaluation
    l2_pred = models_bundle["model_l2"].predict([[features['Sep_NDVI'], features['Nov_NDVI']]])[0]
    
    # Level 3 Structural Identification
    if l2_pred == 'Kharif':
        crop = models_bundle["model_l3_kharif"].predict([[features['Sep_RVI'], features['Sep_VH']]])[0]
        stage = "Maturation/Harvest Stage"
    else:
        crop = models_bundle["model_l3_rabi"].predict([[features['Nov_RVI'], features['Nov_VH']]])[0]
        stage = "Sowing/Vegetative Stage"

    # Moisture Stress Assessment (SVR Model)
    stress_val = float(models_bundle["model_stress"].predict([[features['Sep_NDWI'], features['Sep_RVI']]])[0])
    stress_val = max(0.0, min(1.0, stress_val))

    # Actionable Irrigation Rules
    if stress_val > 0.65:
        status, action, depth, dial = "CRITICAL DROUGHT", "Immediate Irrigation Needed within 24 Hours!", "35 - 45 mm", -15
    elif stress_val > 0.35:
        status, action, depth, dial = "MILD STRESS", "Schedule Irrigation within next 3 to 5 Days.", "20 - 25 mm", -5
    else:
        status, action, depth, dial = "HEALTHY / OPTIMAL", "No Action Needed. Soil moisture levels adequate.", "0 mm", 8

    return crop, stage, round(stress_val, 2), status, action, depth, dial

# 4. Web Routes Configuration
@app.route('/')
def home_page():
    # Serves your main UI interface file
    return render_template('index.html')

@app.route('/get_advisory', methods=['POST'])
def get_advisory_endpoint():
    # Receives map/farm selections from the UI
    input_data = request.json
    
    crop, stage, stress, status, action, depth, dial = run_isro_prediction(input_data)
    
    # Packages the metrics into clean JSON for your Javascript cards
    return jsonify({
        "Crop_Type": crop,
        "Growth_Stage": stage,
        "Stress_Index": stress,
        "Advisory_Status": status,
        "Recommended_Action": action,
        "Water_Depth": depth,
        "Water_Balance_Dial": dial
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
