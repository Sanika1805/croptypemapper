# 🛰️ ISRO Automated Crop Monitoring & Moisture Stress Dashboard

An AI-driven, automated system for high-precision, fine-grained **Crop Type Classification**, **Stage-Wise Phenological Mapping**, and **Moisture Stress Detection**. This project utilizes multi-source satellite data fusion (Optical + Microwave SAR) processed hierarchically to deliver actionable irrigation advisories to the field level.

---

## 🧭 Project Architecture Overview

Rather than forcing a single machine learning model to predict multiple complex variables, this system utilizes a **Level-by-Level Hierarchical Classification Framework**. This mirrors official remote sensing methodologies by applying biological and structural filtering layers:

```text
       [ Raw Satellite Data ]
                 │
                 ▼
[ LEVEL 1: LAND COVER FILTER (Random Forest) ]
        /                 \
       ▼                   ▼
[ Non-Vegetation ]    [ Vegetation ]
(Urban, Water, Soil)         │
                             ▼
  [ LEVEL 2: SEASON/FAMILY FILTER (NDVI Time-Series) ]
          /                   \
         ▼                     ▼
  [ Kharif Crops ]       [ Rabi Crops ]
 (Monsoon: Rice, Maize) (Winter: Wheat, Mustard)
                               │
                               ▼
  [ LEVEL 3: STRUCTURAL / SAR FILTER (RVI & VH Backscatter) ]
          /                   \
         ▼                     ▼
[ Broad-Leaf / Dense ]  [ Narrow / Grass-like ]
   (Cotton, Maize)           (Rice, Wheat)
```

### 🛰️ The Data Fusion Layer
* **Optical Data (Sentinel-2 / LISS-III):** Used to compute **NDVI** (Normalized Difference Vegetation Index) for growth vigor and **NDWI** (Normalized Difference Water Index) for canopy liquid moisture status.
* **Microwave SAR Data (Sentinel-1):** Used to compute the **RVI** (Radar Vegetation Index) and raw VV/VH polarization trends. SAR radar pulses pass completely through clouds, tracking soil moisture and plant volume even during thick monsoon weather.

---

## 🛠️ The Core AI/ML Engine

* **Level 1 Classifier:** Random Forest Mask separating bare soil and roads from active farming regions using peak seasonal greenness indicators.
* **Level 2 Classifier:** Multi-Temporal Random Forest Model calculating the slope of seasonal trends over July, September, and November intervals to split crops into Monsoon (Kharif) and Winter (Rabi) cycles.
* **Level 3 Classifier:** Structural shape recognition engine analyzing geometric radar wave scatter patterns to isolate the exact species signature.
* **Moisture Stress Assessment:** A **Support Vector Regressor (SVR)** mapping leaf hydration deficits and volumetric soil data to yield an index score bounded strictly between `0.0` (optimal) and `1.0` (severe drought).
* **Advisory Decision Engine:** An automated deterministic threshold loop transforming predictive analytics into direct farming directions (e.g., precise millimetric irrigation depths).

---

## 📁 Project Directory Structure

Ensure your workspace matches this directory format:

```text
ISRO_crops/
│
├── isro_crop_models.pkl         # Trained ML weights exported from Google Colab
├── main.py                      # Flask Web App backend framework server
├── append_coordinates_helper.py # Automation tool created during utility sweeps
├── requirements.txt             # Verified framework baseline dependencies
├── .gitignore                   # Git configuration
└── templates/
    └── index.html               # High-fidelity dark mode dashboard panel
```

---

## 🚀 Step-by-Step Installation & Running Guide

Follow these steps to deploy and view your functional interactive presentation dashboard locally:

### 1. Clone the Repository
Open your terminal and clone the repository to your local machine:
```bash
git clone https://github.com/YourUsername/croptypemapper.git
cd croptypemapper
```

### 2. Install System Dependencies
Install the required Python packages using the provided `requirements.txt` file. We recommend using a virtual environment.
```bash
pip install -r requirements.txt
```
*(Alternatively, install the core requirements manually using: `pip install flask numpy pandas scikit-learn joblib`)*

### 3. Boot Up the Backend Server Wrapper
Execute the main server routing script to initialize the application and load your trained weights bundle (`isro_crop_models.pkl`):
```bash
python main.py
```
Upon a successful boot, your terminal console will display:
`🚀 ML Models loaded successfully from pickle file!` followed by a local network hosting link.

### 4. Access the Dashboard App View
Open your web browser and navigate to your local interface server:
👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

### 5. Interactive Simulation Testing
Use the **Controls Sidebar Menu** to select different target farm zones (e.g., Punjab Rice Area, Dry Soil Zone). The frontend JavaScript loop will send the coordinate signatures to your machine learning models, instantly recalculating and displaying custom classification layers, stress charts, and millimetric irrigation advisories without refreshing the webpage.
