from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load model, scaler and features
model = joblib.load('model/fraud_model.pkl')
scaler = joblib.load('model/scaler.pkl')
features_list = joblib.load('model/features.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'features' not in data:
            return jsonify({"error": "No features provided"}), 400

        features = data['features']
        
        # Convert to DataFrame with correct columns
        features_df = pd.DataFrame([features], columns=features_list)
        
        # Scale only Time and Amount (very important)
        features_df[['Time', 'Amount']] = scaler.transform(features_df[['Time', 'Amount']])
        
        # Make prediction
        prediction = model.predict(features_df)[0]
        probability = model.predict_proba(features_df)[0][1]
        
        return jsonify({
            "fraud": int(prediction),
            "probability": float(probability * 100)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=True)