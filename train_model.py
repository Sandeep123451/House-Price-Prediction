import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import joblib
import os
import re

def clean_col_names(df):
    new_cols = []
    for col in df.columns:
        new_col = col.lower().strip()
        new_col = re.sub(r"[^a-z0-9_]+", '_', new_col).strip('_')
        new_cols.append(new_col)
    df.columns = new_cols
    for col in df.columns:
        if 'no' in col and 'bedrooms' in col:
            df = df.rename(columns={col: 'bedrooms'})
    return df

print("🚀 ADVANCED MODEL TRAINING SCRIPT (WITH TARGET ENCODING)")

# --- Data Preparation with Target Encoding ---
city_files = ['Bangalore.csv', 'Chennai.csv', 'Delhi.csv', 'Hyderabad.csv', 'Kolkata.csv', 'Mumbai.csv']
all_city_dfs = []
master_locality_price_map = {}

print("\nProcessing raw city data for target encoding...")
# --- UPDATED PATH LOGIC HERE ---
data_folder = 'data'
for city_file in city_files:
    file_path = os.path.join(data_folder, city_file) # Create full path
    if not os.path.exists(file_path):
        print(f"⚠️ Warning: {file_path} not found. Skipping.")
        continue
    
    df = pd.read_csv(file_path) # Read from the full path
    df = clean_col_names(df)
    
    city_name = city_file.replace('.csv', '')
    df['city'] = city_name
    print(f"✓ Processing {city_name} data...")
    
    if 'location' in df.columns and 'price' in df.columns:
        locality_price_map = df.groupby('location')['price'].mean().to_dict()
        df['locality_encoded_price'] = df['location'].map(locality_price_map)
        master_locality_price_map.update(locality_price_map)
    
    all_city_dfs.append(df)

if not all_city_dfs:
    raise FileNotFoundError("No city CSV files found in 'data/' folder! Please place them there.")

master_df = pd.concat(all_city_dfs, ignore_index=True)
print("\n✓ All city data combined.")

# --- Feature Engineering ---
print("🔬 Performing final feature engineering...")
core_features = ['price', 'area', 'bedrooms', 'resale', 'city', 'locality_encoded_price']
categorical_features = ['city']

amenity_cols = [
    'maintenancestaff', 'gymnasium', 'swimmingpool', 'landscapedgardens', 'joggingtrack', 'rainwaterharvesting', 
    'indoorgames', 'shoppingmall', 'intercom', 'sportsfacility', 'atm', 'clubhouse', 'school', '24x7security', 
    'powerbackup', 'carparking', 'staffquarter', 'cafeteria', 'multipurposeroom', 'hospital', 'washingmachine', 
    'gasconnection', 'ac', 'wifi', 'children_splayarea', 'liftavailable', 'bed', 'vaastucompliant', 'microwave', 
    'golfcourse', 'tv', 'diningtable', 'sofa', 'wardrobe', 'refrigerator'
]
existing_amenity_cols = [col for col in amenity_cols if col in master_df.columns]
master_df['amenity_count'] = master_df[existing_amenity_cols].sum(axis=1)

final_features = core_features + ['amenity_count']
df_model_ready = master_df[final_features].dropna()

# --- Model Training ---
X = df_model_ready.drop('price', axis=1)
y = df_model_ready['price']

label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

feature_columns = X.columns.tolist()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numerical_cols = ['area', 'bedrooms', 'resale', 'amenity_count', 'locality_encoded_price']
scaler = StandardScaler()
X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
print("✓ Numerical features scaled.")

print("\nTraining Final XGBoost Regressor...")
model = XGBRegressor(n_estimators=200, random_state=42, n_jobs=-1, learning_rate=0.1, max_depth=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
final_r2_score = r2_score(y_test, y_pred)

print("\n" + "="*50)
print("🎉 FINAL TRAINING COMPLETE!")
print(f"🏆 Final R² Score: {final_r2_score:.4f}")
print("="*50)

# --- Saving all components ---
model_dir = 'models'
os.makedirs(model_dir, exist_ok=True)
joblib.dump(model, os.path.join(model_dir, 'house_price_model.pkl'))
joblib.dump(scaler, os.path.join(model_dir, 'scaler.pkl'))
joblib.dump(feature_columns, os.path.join(model_dir, 'feature_columns.pkl'))
joblib.dump(label_encoders, os.path.join(model_dir, 'label_encoders.pkl'))
joblib.dump(master_locality_price_map, os.path.join(model_dir, 'locality_price_map.pkl'))

print(f"✓ Final, most accurate model saved successfully.")