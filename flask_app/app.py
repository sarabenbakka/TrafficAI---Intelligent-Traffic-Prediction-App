"""
Flask Web Application for Intelligent Traffic Prediction
=========================================================

Project: "Approche intelligente pour la prédiction du trafic routier"
Description: Lightweight offline-friendly web application for traffic volume prediction
             using a pre-trained Random Forest model.

Author: Research Project Team
"""

from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os

# =============================================================================
# Flask Application Initialization
# =============================================================================
app = Flask(__name__)

# =============================================================================
# Load Pre-trained ML Model and Encoder
# =============================================================================
# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the Random Forest model and weather encoder
try:
    model = joblib.load(os.path.join(BASE_DIR, 'traffic_model.pkl'))
    encoder = joblib.load(os.path.join(BASE_DIR, 'weather_encoder.pkl'))
    print("[OK] Model and encoder loaded successfully!")
except FileNotFoundError as e:
    print(f"[ERROR] Error loading model files: {e}")
    model = None
    encoder = None

# =============================================================================
# Weather Categories (for dropdown menu)
# =============================================================================
WEATHER_OPTIONS = [
    ('Clear', 'Ensoleillé ☀️'),
    ('Clouds', 'Nuageux ☁️'),
    ('Rain', 'Pluvieux 🌧️'),
    ('Drizzle', 'Bruine 🌦️'),
    ('Thunderstorm', 'Orage ⛈️'),
    ('Snow', 'Neigeux ❄️'),
    ('Fog', 'Brouillard 🌫️'),
    ('Mist', 'Brume 🌁'),
    ('Haze', 'Brume sèche'),
    ('Smoke', 'Fumée'),
    ('Squall', 'Rafale 💨')
]

# Days of the week (French)
DAYS_OF_WEEK = [
    (0, 'Lundi'),
    (1, 'Mardi'),
    (2, 'Mercredi'),
    (3, 'Jeudi'),
    (4, 'Vendredi'),
    (5, 'Samedi'),
    (6, 'Dimanche')
]

# Months (French)
MONTHS = [
    (1, 'Janvier'), (2, 'Février'), (3, 'Mars'),
    (4, 'Avril'), (5, 'Mai'), (6, 'Juin'),
    (7, 'Juillet'), (8, 'Août'), (9, 'Septembre'),
    (10, 'Octobre'), (11, 'Novembre'), (12, 'Décembre')
]

# =============================================================================
# Helper Functions
# =============================================================================

def classify_traffic(volume):
    """
    Classify traffic level based on predicted volume.
    
    Based on dataset statistics:
    - Low: < 25th percentile (< 1193)
    - Medium: 25th-75th percentile (1193-4933)
    - High: > 75th percentile (> 4933)
    
    Args:
        volume (int): Predicted traffic volume
        
    Returns:
        tuple: (level_en, level_fr, color, emoji)
    """
    if volume < 1193:
        return ('Low', 'Faible', '#10b981', '🟢')
    elif volume <= 4933:
        return ('Medium', 'Moyen', '#f59e0b', '🟡')
    else:
        return ('High', 'Élevé', '#ef4444', '🔴')


def get_recommendation(traffic_level, hour, weather):
    """
    Generate a recommendation message based on traffic conditions.
    
    Args:
        traffic_level (str): Traffic level ('Low', 'Medium', 'High')
        hour (int): Hour of the day (0-23)
        weather (str): Weather condition
        
    Returns:
        str: Recommendation message
    """
    # Base recommendations
    recommendations = {
        'Low': "✅ Conditions de circulation idéales. Voyagez en toute tranquillité!",
        'Medium': "⚠️ Trafic modéré. Prévoyez 10-15 minutes supplémentaires.",
        'High': "🚨 Trafic dense. Évitez si possible ou prévoyez 30-50% de temps supplémentaire."
    }
    
    message = recommendations.get(traffic_level, "")
    
    # Add rush hour warning
    if 7 <= hour <= 9 or 17 <= hour <= 19:
        if traffic_level == 'High':
            message += " | 🌆 Heure de pointe!"
        else:
            message += " | 🏙️ Période de pointe habituelle."
    
    # Add weather-specific advice
    if weather.lower() in ['rain', 'drizzle', 'thunderstorm']:
        message += " | 🌧️ Conduisez prudemment (météo défavorable)."
    elif weather.lower() in ['snow']:
        message += " | ❄️ Conditions hivernales: vigilance requise."
    elif weather.lower() in ['fog', 'mist']:
        message += " | 🌫️ Visibilité réduite: adaptez votre vitesse."
    
    return message


def predict_traffic(hour, day_of_week, month, temperature, rain, snow, clouds, weather):
    """
    Make a traffic prediction using the ML model.
    
    Args:
        hour (int): Hour of the day (0-23)
        day_of_week (int): Day of the week (0-6)
        month (int): Month (1-12)
        temperature (float): Temperature in Celsius
        rain (float): Rain in mm
        snow (float): Snow in mm
        clouds (int): Cloud coverage (0-100%)
        weather (str): Weather condition
        
    Returns:
        dict: Prediction results
    """
    if model is None or encoder is None:
        return {'error': 'Model not loaded'}
    
    try:
        # Convert temperature to Kelvin (as used in training)
        temp_kelvin = float(temperature) + 273.15
        
        # Encode weather condition
        weather_array = np.array([weather])
        weather_encoded = encoder.transform(weather_array)[0]
        
        # Prepare input data (same order as training)
        input_data = pd.DataFrame({
            'temp': [temp_kelvin],
            'rain_1h': [rain],
            'snow_1h': [snow],
            'clouds_all': [clouds],
            'hour': [hour],
            'dayofweek': [day_of_week],
            'month': [month],
            'weather_main': [weather_encoded]
        })
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction = max(0, int(prediction))  # Ensure positive integer
        
        # Classify traffic level
        level_en, level_fr, color, emoji = classify_traffic(prediction)
        
        # Get recommendation
        recommendation = get_recommendation(level_en, hour, weather)
        
        return {
            'success': True,
            'predicted_volume': prediction,
            'traffic_level_en': level_en,
            'traffic_level_fr': level_fr,
            'color': color,
            'emoji': emoji,
            'recommendation': recommendation
        }
        
    except Exception as e:
        return {'error': str(e)}


# =============================================================================
# Flask Routes
# =============================================================================

@app.route('/')
def index():
    """
    Main route - Display the prediction interface.
    """
    return render_template(
        'index.html',
        weather_options=WEATHER_OPTIONS,
        days_of_week=DAYS_OF_WEEK,
        months=MONTHS,
        prediction=None
    )


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction route - Process form data and return prediction.
    """
    try:
        # Get form data
        hour = int(request.form.get('hour', 12))
        day_of_week = int(request.form.get('day_of_week', 0))
        month = int(request.form.get('month', 1))
        temperature = float(request.form.get('temperature', 20))
        rain = float(request.form.get('rain', 0))
        snow = float(request.form.get('snow', 0))
        clouds = int(request.form.get('clouds', 50))
        
        # Get multiple weather conditions (checkboxes)
        weather_list = request.form.getlist('weather')
        if not weather_list:
            weather_list = ['Clear']
        
        # Use the first weather condition for prediction (primary condition)
        # For multiple conditions, we average the predictions
        if len(weather_list) == 1:
            weather = weather_list[0]
            result = predict_traffic(
                hour, day_of_week, month,
                temperature, rain, snow, clouds, weather
            )
        else:
            # Multiple weather conditions: average the predictions
            total_volume = 0
            for w in weather_list:
                pred = predict_traffic(
                    hour, day_of_week, month,
                    temperature, rain, snow, clouds, w
                )
                if 'error' in pred:
                    result = pred
                    break
                total_volume += pred['predicted_volume']
            else:
                avg_volume = int(total_volume / len(weather_list))
                level_en, level_fr, color, emoji = classify_traffic(avg_volume)
                recommendation = get_recommendation(level_en, hour, weather_list[0])
                result = {
                    'success': True,
                    'predicted_volume': avg_volume,
                    'traffic_level_en': level_en,
                    'traffic_level_fr': level_fr,
                    'color': color,
                    'emoji': emoji,
                    'recommendation': recommendation,
                    'weather_count': len(weather_list)
                }
        
        # Render template with prediction results
        return render_template(
            'index.html',
            weather_options=WEATHER_OPTIONS,
            days_of_week=DAYS_OF_WEEK,
            months=MONTHS,
            prediction=result,
            # Pass back form values to keep them selected
            form_data={
                'hour': hour,
                'day_of_week': day_of_week,
                'month': month,
                'temperature': temperature,
                'rain': rain,
                'snow': snow,
                'clouds': clouds,
                'weather': weather_list
            }
        )
        
    except Exception as e:
        return render_template(
            'index.html',
            weather_options=WEATHER_OPTIONS,
            days_of_week=DAYS_OF_WEEK,
            months=MONTHS,
            prediction={'error': str(e)}
        )


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    API endpoint for JSON predictions (optional).
    """
    try:
        data = request.get_json()
        
        result = predict_traffic(
            data.get('hour', 12),
            data.get('day_of_week', 0),
            data.get('month', 1),
            data.get('temperature', 20),
            data.get('rain', 0),
            data.get('snow', 0),
            data.get('clouds', 50),
            data.get('weather', 'Clear')
        )
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400


# =============================================================================
# Dataset Statistics Functions
# =============================================================================

def load_dataset_stats():
    """
    Load and calculate statistics from the dataset.
    """
    try:
        # Load dataset from parent directory
        dataset_path = os.path.join(BASE_DIR, '..', 'Metro_Interstate_Traffic_Volume.csv')
        df = pd.read_csv(dataset_path)
        
        # Parse datetime
        df['date_time'] = pd.to_datetime(df['date_time'])
        df['hour'] = df['date_time'].dt.hour
        df['dayofweek'] = df['date_time'].dt.dayofweek
        df['month'] = df['date_time'].dt.month
        
        # Basic statistics
        stats = {
            'total_records': len(df),
            'min_volume': int(df['traffic_volume'].min()),
            'max_volume': int(df['traffic_volume'].max()),
            'mean_volume': int(df['traffic_volume'].mean()),
            'median_volume': int(df['traffic_volume'].median()),
            'std_volume': int(df['traffic_volume'].std()),
        }
        
        # Traffic by hour (average)
        hourly = df.groupby('hour')['traffic_volume'].mean().round().astype(int).to_dict()
        stats['hourly_traffic'] = [hourly.get(i, 0) for i in range(24)]
        
        # Traffic by day of week (average)
        daily = df.groupby('dayofweek')['traffic_volume'].mean().round().astype(int).to_dict()
        stats['daily_traffic'] = [daily.get(i, 0) for i in range(7)]
        
        # Traffic by month (average)
        monthly = df.groupby('month')['traffic_volume'].mean().round().astype(int).to_dict()
        stats['monthly_traffic'] = [monthly.get(i, 0) for i in range(1, 13)]
        
        # Weather distribution
        weather_counts = df['weather_main'].value_counts().to_dict()
        stats['weather_distribution'] = weather_counts
        
        # Temperature range
        stats['temp_min'] = round(df['temp'].min() - 273.15, 1)
        stats['temp_max'] = round(df['temp'].max() - 273.15, 1)
        
        return stats
    except Exception as e:
        print(f"[ERROR] Failed to load dataset stats: {e}")
        return None

# Pre-load statistics at startup
DATASET_STATS = load_dataset_stats()
if DATASET_STATS:
    print(f"[OK] Dataset statistics loaded: {DATASET_STATS['total_records']} records")


@app.route('/api/stats')
def get_stats():
    """
    API endpoint to get dataset statistics for charts.
    """
    if DATASET_STATS:
        return jsonify(DATASET_STATS)
    return jsonify({'error': 'Statistics not available'}), 500


# =============================================================================
# Run the Application
# =============================================================================
if __name__ == '__main__':
    print("\n" + "="*60)
    print("Traffic Prediction Web Application")
    print("="*60)
    print("Project: Approche intelligente pour la prediction du trafic routier")
    print("Running on: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
