from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# --- Load all final model components ---
try:
    model_path = 'models/'
    model = joblib.load(os.path.join(model_path, 'house_price_model.pkl'))
    scaler = joblib.load(os.path.join(model_path, 'scaler.pkl'))
    feature_columns = joblib.load(os.path.join(model_path, 'feature_columns.pkl'))
    label_encoders = joblib.load(os.path.join(model_path, 'label_encoders.pkl'))
    locality_price_map = joblib.load(os.path.join(model_path, 'locality_price_map.pkl'))
    
    # Create a structured dictionary for the dropdowns
    city_files = ['Bangalore.csv', 'Chennai.csv', 'Delhi.csv', 'Hyderabad.csv', 'Kolkata.csv', 'Mumbai.csv']
    location_data = {}
    
    # --- UPDATED PATH LOGIC HERE ---
    data_folder = 'data'
    for city_file in city_files:
        file_path = os.path.join(data_folder, city_file) # Create full path
        if os.path.exists(file_path):
            city_name = city_file.replace('.csv', '')
            df = pd.read_csv(file_path) # Read from the full path
            localities = sorted(df['Location'].unique().tolist())
            location_data[city_name] = localities

    print("✓ Model and all components loaded successfully.")
    
except Exception as e:
    print(f"✗ Error loading model components: {e}")
    model = None
    location_data = {}

@app.route('/')
def welcome():
    """Render the new welcome page."""
    return render_template('welcome.html')

@app.route('/predict_page')
def predict_page():
    """Render the main prediction page with the list of cities."""
    cities = sorted(location_data.keys())
    return render_template('index.html', cities=cities)

@app.route('/get_localities', methods=['POST'])
def get_localities():
    """Get localities for a selected city."""
    city = request.json.get('city')
    localities = location_data.get(city, [])
    return jsonify(localities)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle the prediction request."""
    if not model:
        return jsonify({'error': 'Model is not loaded properly.'}), 500

    try:
        data = request.json
        
        input_features = {}
        input_features['area'] = float(data['area'])
        input_features['bedrooms'] = int(data['bedrooms'])
        input_features['resale'] = int(data['resale'])
        
        amenity_keys = ['gymnasium', 'swimmingpool', 'carparking', 'liftavailable', '24x7security']
        input_features['amenity_count'] = sum([int(data.get(key, 0)) for key in amenity_keys])

        input_features['city'] = label_encoders['city'].transform([data['city']])[0]
        input_features['locality_encoded_price'] = locality_price_map.get(data['locality'], 0)

        input_df = pd.DataFrame([input_features])[feature_columns]
        
        numerical_cols = ['area', 'bedrooms', 'resale', 'amenity_count', 'locality_encoded_price']
        input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
        
        prediction = model.predict(input_df)[0]
        prediction = max(0, prediction)

        return jsonify({'success': True, 'predicted_price': round(prediction)})
    except Exception as e:
        return jsonify({'success': False, 'error': f"An error occurred: {e}"}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)