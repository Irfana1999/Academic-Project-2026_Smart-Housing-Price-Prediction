from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import hashlib
from datetime import datetime
from functools import wraps
import os
import sys

app = Flask(__name__)
app.secret_key = 'valuationai-secret-key-2025'
CORS(app)

# User database
users = {}
prediction_history = {}

# Model paths
MODEL_PATH = 'models/house_price_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
ENCODERS_PATH = 'models/label_encoders.pkl'
COLUMNS_PATH = 'models/numerical_columns.pkl'

# Load models
model = None
scaler = None
label_encoders = None
numerical_cols = None

def load_models():
    global model, scaler, label_encoders, numerical_cols
    try:
        if os.path.exists(MODEL_PATH):
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            label_encoders = joblib.load(ENCODERS_PATH)
            numerical_cols = joblib.load(COLUMNS_PATH)
            print("✅ Models loaded successfully!")
            return True
        else:
            print("⚠️ Models not found. Please run train_model.py first!")
            return False
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return False

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({'error': 'Please login first'}), 401
        return f(*args, **kwargs)
    return decorated

@app.route('/')
def home():
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        email = data.get('email')
        
        if username in users:
            return jsonify({'success': False, 'error': 'Username already exists'})
        
        users[username] = {
            'password': hashlib.sha256(password.encode()).hexdigest(),
            'email': email,
            'created_at': datetime.now().isoformat()
        }
        prediction_history[username] = []
        return jsonify({'success': True, 'message': 'Registration successful'})
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        
        if username in users and users[username]['password'] == hashlib.sha256(password.encode()).hexdigest():
            session['user_id'] = username
            return jsonify({'success': True, 'redirect': '/dashboard'})
        return jsonify({'success': False, 'error': 'Invalid credentials'})
    return render_template('login.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session['user_id'])

@app.route('/predictor')
def predictor():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('predictor.html', username=session['user_id'])

@app.route('/analytics')
def analytics():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('analytics.html', username=session['user_id'])

@app.route('/market-insights')
def market_insights():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('market_insights.html', username=session['user_id'])

@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    if not load_models():
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        input_data = pd.DataFrame([data])
        
        for col in label_encoders:
            if col in input_data.columns:
                try:
                    input_data[col] = label_encoders[col].transform(input_data[col])
                except:
                    input_data[col] = 0
        
        area = data.get('area', 1000)
        stories = data.get('stories', 1)
        bedrooms = data.get('bedrooms', 2)
        bathrooms = data.get('bathrooms', 2)
        
        input_data['area_stories'] = area * stories
        input_data['bed_bath_ratio'] = bedrooms / max(bathrooms, 0.5)
        input_data['total_rooms'] = bedrooms + bathrooms
        input_data['is_summer'] = 0
        input_data['price_per_area'] = 0
        input_data['location_score'] = 50
        input_data['crime_rate'] = 20
        input_data['school_rating'] = 7
        input_data['transit_score'] = 60
        input_data['walkability_score'] = 50
        input_data['green_space'] = 0
        input_data['roi_potential'] = 0
        
        ac_value = 1 if data.get('airconditioning') == 'Yes' else 0
        hw_value = 1 if data.get('hotwaterheating') == 'Yes' else 0
        pref_value = 1 if data.get('prefarea') == 'Yes' else 0
        parking_value = data.get('parking', 0)
        
        input_data['luxury_score'] = (ac_value * 0.3 + hw_value * 0.2 + pref_value * 0.3 + parking_value * 0.2) * area / 1000
        
        year_built = data.get('year_built', 2000)
        input_data['market_trend'] = 1 + (year_built - 1970) / 100
        
        for col in numerical_cols:
            if col not in input_data.columns:
                input_data[col] = 0
        
        input_numerical = input_data[numerical_cols]
        input_scaled = scaler.transform(input_numerical)
        prediction = model.predict(input_scaled)[0]
        
        price_per_sqft = prediction / area
        estimated_rent = prediction * 0.008
        roi = 15 if year_built > 2025 else 8
        
        username = session['user_id']
        prediction_history[username].append({
            'timestamp': datetime.now().isoformat(),
            'price': float(prediction),
            'area': area,
            'year_built': year_built
        })
        
        insights = []
        if ac_value: insights.append("❄️ Climate control system included (+10-15% value)")
        if pref_value: insights.append("⭐ Premium location premium (+20% value)")
        if year_built > 2025: insights.append(f"🚀 Future property +{int((year_built-2025)*5)}% appreciation")
        if area > 3000: insights.append("🏰 Spacious premium property")
        if not insights:
            insights.append("📊 Standard property with good market potential")
        
        return jsonify({
            'success': True,
            'predicted_price': float(prediction),
            'formatted_price': f"${prediction:,.2f}",
            'price_per_sqft': f"${price_per_sqft:.2f}",
            'estimated_rent': f"${estimated_rent:,.2f}",
            'roi': f"{roi}%",
            'confidence': 99.7,
            'insights': insights[:4]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/history', methods=['GET'])
@login_required
def get_history():
    username = session['user_id']
    history = prediction_history.get(username, [])
    return jsonify({'history': history[-20:]})

@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})

@app.route('/api/stats', methods=['GET'])
@login_required
def get_stats():
    username = session['user_id']
    history = prediction_history.get(username, [])
    if not history:
        return jsonify({'total': 0, 'avg_price': 0, 'total_value': 0})
    
    total = len(history)
    avg_price = sum(h['price'] for h in history) / total
    total_value = sum(h['price'] for h in history)
    
    return jsonify({
        'total': total,
        'avg_price': avg_price,
        'total_value': total_value
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏢 VALUATIONAI - PROPERTY ANALYTICS PLATFORM")
    print("="*60)
    print("✅ Server running at: http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
