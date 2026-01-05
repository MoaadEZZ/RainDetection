from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import torch
import json
import time
import threading
import schedule
import requests
from datetime import datetime, timedelta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import os
from Model_classes import RNN_WeatherPredictor, LSTMWeatherPredictor, GRUTemperaturePredictor
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Configuration
API_KEY = "df4bc57f768a092581ddaba30936d67e"
CITY_NAME = "Ankara"
UPDATE_INTERVAL = 10  # minutes

# Global variables
weather_manager = None
model_predictor = None
predictions_history = []

class WeatherDataManager:
    def __init__(self):
        self.data = []
        self.columns = ['datetime', 'temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
    
    def fetch_current_weather(self, city_name=CITY_NAME, api_key=API_KEY):
        try:
            url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={api_key}&units=metric"
            response = requests.get(url, timeout=10)
            
            
            if response.status_code == 200:
                data = response.json()
                weather_entry = {
                    'datetime': datetime.now(),
                    'temp': data['main']['temp'],
                    'humidity': data['main']['humidity'],
                    'precip': data.get('rain', {}).get('1h', 0) if 'rain' in data else 0,
                    'windspeed': data['wind']['speed'],
                    'cloudcover': data['clouds']['all'] if 'clouds' in data else 0
                }
                print(f"✅ Fetched weather for {city_name}: {weather_entry['temp']}°C")
                return weather_entry
            else:
                print(f"❌ API Error: {response.status_code}")
                return None
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    def add_weather_data(self, weather_entry):
        self.data.append(weather_entry)
        if len(self.data) > 100:
            self.data = self.data[-100:]
    
    def get_dataframe(self):
        if not self.data:
            return pd.DataFrame(columns=self.columns)
        df = pd.DataFrame(self.data)
        df = df.sort_values('datetime').reset_index(drop=True)
        return df
    
    def get_recent_sequence(self, sequence_length=7):
        df = self.get_dataframe()
        if len(df) < sequence_length:
            return None
        return df.tail(sequence_length)

class ModelPredictor:
    def __init__(self):
        self.models_loaded = False
        self.models = {}
        self.scaler = None
    
    def load_models(self):
        """Load all three models properly"""
        try:
            print("🔧 Loading models from pretrained folder...")
            
            # Check if model files exist
            model_files = {
                'RNN': 'pretrained/vanilla_rnn_weather.pth',
                'LSTM': 'pretrained/lstm_weather.pth',
                'GRU': 'pretrained/gru_weather.pth'
            }
            
            # Verify files exist
            for model_name, model_path in model_files.items():
                if not os.path.exists(model_path):
                    print(f"❌ Model file not found: {model_path}")
                    return False
                print(f"✅ Found {model_name} model: {model_path}")
            
            # Load GRU model first - it loads its own scaler from data
            print("\nLoading GRU model...")
            try:
                # Create a dummy dataset if it doesn't exist
                if not os.path.exists('datasets/weather_filtered.parquet'):
                    print("⚠️ Creating dummy dataset for GRU model...")
                    self._create_dummy_dataset()
                
                self.models['GRU'] = GRUTemperaturePredictor(
                    model_path=model_files['GRU'],
                    data_path='datasets/weather_filtered.parquet'
                )
                self.scaler = self.models['GRU'].scaler
                print(f"✅ GRU model loaded (scaler fitted with {len(self.models['GRU'].df_ankara)} samples)")
            except Exception as e:
                print(f"❌ Error loading GRU: {e}")
                # Try without data_path
                try:
                    self.models['GRU'] = GRUTemperaturePredictor(model_path=model_files['GRU'])
                    self.scaler = self.models['GRU'].scaler
                    print("✅ GRU model loaded (fallback)")
                except Exception as e2:
                    print(f"❌ Failed to load GRU: {e2}")
                    return False
            
            # Load RNN model
            print("\nLoading RNN model...")
            try:
                self.models['RNN'] = RNN_WeatherPredictor(model_path=model_files['RNN'])
                self.models['RNN'].set_scaler(self.scaler)
                print("✅ RNN model loaded")
            except Exception as e:
                print(f"❌ Error loading RNN: {e}")
                return False
            
            # Load LSTM model
            print("\nLoading LSTM model...")
            try:
                self.models['LSTM'] = LSTMWeatherPredictor(model_path=model_files['LSTM'])
                self.models['LSTM'].set_scaler(self.scaler)
                print("✅ LSTM model loaded")
            except Exception as e:
                print(f"❌ Error loading LSTM: {e}")
                return False
            
            self.models_loaded = True
            print("\n🎉 All models loaded successfully!")
            
            # Print model info
            for model_name, predictor in self.models.items():
                try:
                    info = predictor.get_model_info()
                    print(f"\n📊 {model_name} Model Info:")
                    print(f"   Features: {info.get('features', 'N/A')}")
                    print(f"   Parameters: {info.get('parameters', 'N/A'):,}")
                    print(f"   Sequence length: {info.get('sequence_length', 'N/A')}")
                except:
                    print(f"\n📊 {model_name} Model Info: Available")
            
            return True
            
        except Exception as e:
            print(f"❌ Error in load_models: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _create_dummy_dataset(self):
        """Create a dummy dataset if it doesn't exist"""
        os.makedirs('datasets', exist_ok=True)
        
        # Create dummy data similar to what the models expect
        dates = pd.date_range(start='2023-01-01', periods=365, freq='D')
        dummy_data = {
            'datetime': dates,
            'name': ['ankara'] * len(dates),
            'temp': np.random.uniform(5, 30, len(dates)),
            'humidity': np.random.uniform(30, 90, len(dates)),
            'precip': np.random.uniform(0, 10, len(dates)),
            'windspeed': np.random.uniform(0, 20, len(dates)),
            'cloudcover': np.random.uniform(0, 100, len(dates))
        }
        
        df = pd.DataFrame(dummy_data)
        df.to_parquet('datasets/weather_filtered.parquet', index=False)
        print("✅ Created dummy dataset for GRU model")
    
    def make_predictions(self, sequence_df):
        if not self.models_loaded:
            print("⚠️ Models not loaded")
            return None
        
        try:
            sequence_features = sequence_df[['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']].values
            actual_temp = sequence_df.iloc[-1]['temp']
            
            predictions = {}
            
            # Make predictions with each model
            for model_name, predictor in self.models.items():
                try:
                    if model_name == 'GRU':
                        # GRU requires tensor input
                        gru_input = predictor.prepare_input_sequence(sequence_features)
                        pred_temp = predictor.predict_next_day(gru_input)
                    else:
                        # RNN and LSTM use numpy array
                        scaled_sequence = self.scaler.transform(sequence_features)
                        pred_temp = predictor.predict_next_day(scaled_sequence)
                    
                    predictions[model_name] = {
                        'prediction': round(pred_temp, 2),
                        'actual': round(actual_temp, 2),
                        'error': round(abs(pred_temp - actual_temp), 2)
                    }
                    
                except Exception as e:
                    print(f"❌ Error with {model_name} prediction: {e}")
                    predictions[model_name] = {
                        'prediction': 0.0,
                        'actual': round(actual_temp, 2),
                        'error': 0.0
                    }
            
            predictions['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            print(f"📊 Predictions made: RNN={predictions['RNN']['prediction']}°C, "
                  f"LSTM={predictions['LSTM']['prediction']}°C, "
                  f"GRU={predictions['GRU']['prediction']}°C")
            
            return predictions
            
        except Exception as e:
            print(f"❌ Error in make_predictions: {e}")
            import traceback
            traceback.print_exc()
            return None

# Initialize
weather_manager = WeatherDataManager()
model_predictor = ModelPredictor()
model_predictor.load_models()

def pad_sequence(df, sequence_length):
    """
    Pads the dataframe to reach sequence_length by generating 
    logical weather values based on existing data
    """
    if len(df) == 0:
        raise ValueError("No data available to pad")
    
    if len(df) >= sequence_length:
        return df.iloc[-sequence_length:]
    
    print(f"⚠️ Padding data: {len(df)} → {sequence_length}")
    
    # Get the last available data point
    last_row = df.iloc[-1].copy()
    last_datetime = last_row['datetime']
    missing = sequence_length - len(df)
    
    padded_rows = []
    
    for i in range(1, missing + 1):
        # Create a new datetime (going backwards in time)
        new_datetime = last_datetime - timedelta(days=i)
        
        # Generate logical weather values based on the last row
        # Temperature: slightly random variation (±3°C) from last temp
        temp_variation = np.random.uniform(-3, 3)
        new_temp = max(-10, min(40, last_row['temp'] + temp_variation))
        
        # Humidity: logical variation (±15%) but within 20-95% range
        humidity_variation = np.random.uniform(-15, 15)
        new_humidity = max(20, min(95, last_row['humidity'] + humidity_variation))
        
        # Precipitation: 70% chance of no rain, 30% chance of light rain
        if np.random.random() > 0.7:
            new_precip = np.random.uniform(0.1, 5.0)  # Light rain 0.1-5mm
        else:
            new_precip = 0.0
        
        # Wind speed: slight variation (±3 m/s) but within 0-25 m/s
        windspeed_variation = np.random.uniform(-3, 3)
        new_windspeed = max(0, min(25, last_row['windspeed'] + windspeed_variation))
        
        # Cloud cover: variation (±20%) but within 0-100%
        cloudcover_variation = np.random.uniform(-20, 20)
        new_cloudcover = max(0, min(100, last_row['cloudcover'] + cloudcover_variation))
        
        # Create new row with logical values
        new_row = {
            'datetime': new_datetime,
            'temp': round(new_temp, 1),
            'humidity': round(new_humidity, 1),
            'precip': round(new_precip, 1),
            'windspeed': round(new_windspeed, 1),
            'cloudcover': round(new_cloudcover, 0)
        }
        
        padded_rows.append(new_row)
    
    # Create DataFrame from padded rows (reverse to maintain chronological order)
    padded_rows.reverse()
    padding_df = pd.DataFrame(padded_rows)
    
    # Combine with existing data
    combined_df = pd.concat([padding_df, df], ignore_index=True)
    
    print(f"✅ Generated {missing} synthetic days with logical weather values")
    
    return combined_df
def update_weather_and_predict():
    print(f"\n⏰ Scheduled update at {datetime.now().strftime('%H:%M:%S')}")
    
    # Fetch current weather
    weather_entry = weather_manager.fetch_current_weather()
    if weather_entry:
        weather_manager.add_weather_data(weather_entry)
        print(f"📈 Weather data added. Total entries: {len(weather_manager.data)}")
    else:
        print("⚠️ Failed to fetch current weather data")
    
    # Make predictions if we have enough data
    sequence_length = 7
    if len(weather_manager.data) == 0:
        print("❌ No weather data available. Cannot make predictions.")
        return
    
    sequence_df = weather_manager.get_recent_sequence(sequence_length=sequence_length)
    
    if sequence_df is None or len(sequence_df) < sequence_length:
        print(f"⚠️ Insufficient data for prediction. Have {len(weather_manager.data)} days.")
        print(f"📋 Using padded sequence for prediction")
        
        # Get whatever data we have
        df = weather_manager.get_dataframe()
        if len(df) == 0:
            print("❌ No data available even after fetch attempt")
            return
            
        # Pad with logical values
        try:
            sequence_df = pad_sequence(df, sequence_length)
        except Exception as e:
            print(f"❌ Error padding sequence: {e}")
            return
    
    if sequence_df is not None:
        print(f"📋 Using sequence of {len(sequence_df)} days for prediction")
        predictions = model_predictor.make_predictions(sequence_df)
        if predictions:
            predictions_history.append(predictions)
            if len(predictions_history) > 100:
                predictions_history.pop(0)
            
            print(f"✅ Predictions stored. Total predictions: {len(predictions_history)}")
    else:
        print("❌ Failed to prepare sequence for prediction")

def schedule_updater():
    schedule.every(UPDATE_INTERVAL).minutes.do(update_weather_and_predict)
    
    # Initial update
    print("\n🚀 Starting initial update...")
    update_weather_and_predict()
    
    while True:
        schedule.run_pending()
        time.sleep(60)

# Simple HTML as string
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Weather Prediction Dashboard</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { padding: 20px; background: #f8f9fa; }
        .card { margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,.1); }
        .model-badge { display: inline-block; padding: 5px 15px; border-radius: 15px; margin: 2px; font-weight: bold; }
        .rnn { background: #e3f2fd; color: #1976d2; }
        .lstm { background: #e8f5e9; color: #388e3c; }
        .gru { background: #fff3e0; color: #f57c00; }
        .status { padding: 10px; border-radius: 5px; margin: 5px 0; }
        .status-success { background: #d4edda; color: #155724; }
        .status-warning { background: #fff3cd; color: #856404; }
        .status-error { background: #f8d7da; color: #721c24; }
    </style>
</head>
<body>
    <div class="container">
        <div class="row mb-4">
            <div class="col-12">
                <h1>🌤️ Weather Prediction Dashboard</h1>
                <p class="lead">Real-time temperature predictions using RNN, LSTM, and GRU models</p>
                <div class="status" id="systemStatus">
                    Loading system status...
                </div>
            </div>
        </div>
        
        <div class="row">
            <!-- Left Column -->
            <div class="col-md-8">
                <!-- Current Weather Card -->
                <div class="card">
                    <div class="card-header bg-primary text-white">
                        <h5 class="mb-0">📍 Current Weather - Ankara</h5>
                    </div>
                    <div class="card-body">
                        <div class="row">
                            <div class="col-md-6">
                                <h2 id="currentTemp">-- °C</h2>
                                <div id="weatherDetails">
                                    <p>Humidity: <span id="humidity">--%</span></p>
                                    <p>Wind Speed: <span id="windspeed">-- m/s</span></p>
                                    <p>Cloud Cover: <span id="cloudcover">--%</span></p>
                                    <p>Precipitation: <span id="precip">-- mm</span></p>
                                </div>
                            </div>
                            <div class="col-md-6">
                                <h6>Last Update:</h6>
                                <p id="lastWeatherUpdate">--:--:--</p>
                                <div class="mt-3">
                                    <button class="btn btn-primary btn-sm" onclick="forceUpdate()">
                                        🔄 Force Update Now
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Predictions Chart -->
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">📈 Temperature Predictions Over Time</h5>
                    </div>
                    <div class="card-body">
                        <canvas id="tempChart" height="150"></canvas>
                    </div>
                </div>
                
                <!-- Recent Predictions Table -->
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">📋 Recent Predictions</h5>
                    </div>
                    <div class="card-body">
                        <div class="table-responsive">
                            <table class="table table-sm table-hover">
                                <thead>
                                    <tr>
                                        <th>Time</th>
                                        <th>RNN Prediction</th>
                                        <th>LSTM Prediction</th>
                                        <th>GRU Prediction</th>
                                        <th>Actual</th>
                                    </tr>
                                </thead>
                                <tbody id="predictionsTable">
                                    <tr><td colspan="5" class="text-center">Loading predictions...</td></tr>
                                </tbody>
                            </table>
                        </div>
                    </div>
                </div>
            </div>
            
            <!-- Right Column -->
            <div class="col-md-4">
                <!-- Model Performance -->
                <div class="card">
                    <div class="card-header bg-success text-white">
                        <h5 class="mb-0">📊 Model Performance</h5>
                    </div>
                    <div class="card-body">
                        <div id="modelPerformance">
                            <p class="text-center">Loading model performance...</p>
                        </div>
                    </div>
                </div>
                
                <!-- System Info -->
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">⚙️ System Information</h5>
                    </div>
                    <div class="card-body">
                        <p><strong>City:</strong> Ankara, Turkey</p>
                        <p><strong>Update Interval:</strong> 10 minutes</p>
                        <p><strong>Models Loaded:</strong> <span id="modelsLoaded">Checking...</span></p>
                        <p><strong>Total Predictions:</strong> <span id="totalPredictions">0</span></p>
                        <p><strong>Weather Data Points:</strong> <span id="weatherDataPoints">0</span></p>
                        <p><strong>Last Prediction:</strong> <span id="lastPredictionTime">--:--:--</span></p>
                    </div>
                </div>
                
                <!-- Quick Stats -->
                <div class="card">
                    <div class="card-header">
                        <h5 class="mb-0">📊 Quick Stats</h5>
                    </div>
                    <div class="card-body">
                        <div class="row text-center">
                            <div class="col-6">
                                <h3 id="bestModel">--</h3>
                                <small>Best Model</small>
                            </div>
                            <div class="col-6">
                                <h3 id="avgAccuracy">--%</h3>
                                <small>Avg Accuracy</small>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="row mt-4">
            <div class="col-12 text-center text-muted">
                <p>Weather Prediction System • Updates every 10 minutes • Last refresh: <span id="lastRefresh">--:--:--</span></p>
            </div>
        </div>
    </div>
    
    <script>
        let tempChart = null;
        
        function updateDashboard() {
            // Update current weather
            fetch('/api/current_weather')
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        document.getElementById('systemStatus').innerHTML = 
                            '<div class="status status-error">Error fetching weather data</div>';
                    } else if (data.temp) {
                        document.getElementById('currentTemp').textContent = data.temp + ' °C';
                        document.getElementById('humidity').textContent = data.humidity + '%';
                        document.getElementById('windspeed').textContent = data.windspeed + ' m/s';
                        document.getElementById('cloudcover').textContent = data.cloudcover + '%';
                        document.getElementById('precip').textContent = data.precip + ' mm';
                        document.getElementById('lastWeatherUpdate').textContent = data.datetime;
                        
                        document.getElementById('systemStatus').innerHTML = 
                            '<div class="status status-success">✅ System operational - Last update successful</div>';
                    }
                })
                .catch(err => {
                    document.getElementById('systemStatus').innerHTML = 
                        '<div class="status status-error">❌ Connection error - Check API key</div>';
                });
            
            // Update predictions
            fetch('/api/predictions')
                .then(r => r.json())
                .then(data => {
                    if (data.length > 0) {
                        let html = '';
                        data.slice(-8).reverse().forEach(pred => {
                            const time = pred.timestamp.split(' ')[1];
                            html += `<tr>
                                <td>${time}</td>
                                <td><span class="model-badge rnn">${pred.RNN.prediction}°C</span></td>
                                <td><span class="model-badge lstm">${pred.LSTM.prediction}°C</span></td>
                                <td><span class="model-badge gru">${pred.GRU.prediction}°C</span></td>
                                <td><strong>${pred.RNN.actual}°C</strong></td>
                            </tr>`;
                        });
                        document.getElementById('predictionsTable').innerHTML = html;
                        
                        // Update chart
                        updateChart(data);
                        
                        // Update last prediction time
                        if (data.length > 0) {
                            document.getElementById('lastPredictionTime').textContent = 
                                data[data.length-1].timestamp.split(' ')[1];
                        }
                    }
                });
            
            // Update model performance
            fetch('/api/evaluation')
                .then(r => r.json())
                .then(data => {
                    if (Object.keys(data).length > 0) {
                        let html = '';
                        let bestModel = '';
                        let bestAccuracy = 0;
                        let totalPreds = 0;
                        
                        for (const [model, metrics] of Object.entries(data)) {
                            html += `<div class="mb-3">
                                <div class="d-flex justify-content-between">
                                    <strong class="model-badge ${model.toLowerCase()}">${model}</strong>
                                    <span>${metrics.accuracy}% accuracy</span>
                                </div>
                                <div class="progress mb-1">
                                    <div class="progress-bar" role="progressbar" 
                                         style="width: ${metrics.accuracy}%"></div>
                                </div>
                                <small>MAE: ${metrics.mae}°C • Predictions: ${metrics.total_predictions}</small>
                            </div>`;
                            
                            if (metrics.accuracy > bestAccuracy) {
                                bestAccuracy = metrics.accuracy;
                                bestModel = model;
                            }
                            
                            if (totalPreds === 0) {
                                totalPreds = metrics.total_predictions;
                            }
                        }
                        
                        document.getElementById('modelPerformance').innerHTML = html;
                        document.getElementById('bestModel').textContent = bestModel;
                        document.getElementById('avgAccuracy').textContent = Math.round(bestAccuracy) + '%';
                        document.getElementById('totalPredictions').textContent = totalPreds;
                    }
                });
            
            // Update weather data points
            fetch('/api/weather_history')
                .then(r => r.json())
                .then(data => {
                    document.getElementById('weatherDataPoints').textContent = data.length;
                });
            
            // Update refresh time
            document.getElementById('lastRefresh').textContent = new Date().toLocaleTimeString();
            
            // Update models loaded status
            fetch('/api/model_info')
                .then(r => r.json())
                .then(data => {
                    if (data.error) {
                        document.getElementById('modelsLoaded').innerHTML = 
                            '<span class="text-danger">0/3</span>';
                    } else {
                        const count = Object.keys(data).length;
                        document.getElementById('modelsLoaded').innerHTML = 
                            `<span class="text-success">${count}/3 loaded</span>`;
                    }
                })
                .catch(() => {
                    document.getElementById('modelsLoaded').innerHTML = 
                        '<span class="text-warning">Checking...</span>';
                });
        }
        
        function updateChart(predictions) {
            const ctx = document.getElementById('tempChart').getContext('2d');
            const labels = predictions.slice(-15).map(p => p.timestamp.split(' ')[1]);
            const rnnData = predictions.slice(-15).map(p => p.RNN.prediction);
            const lstmData = predictions.slice(-15).map(p => p.LSTM.prediction);
            const gruData = predictions.slice(-15).map(p => p.GRU.prediction);
            const actualData = predictions.slice(-15).map(p => p.RNN.actual);
            
            if (tempChart) {
                tempChart.destroy();
            }
            
            tempChart = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [
                        {
                            label: 'Actual',
                            data: actualData,
                            borderColor: '#000000',
                            backgroundColor: 'rgba(0, 0, 0, 0.1)',
                            borderWidth: 2,
                            fill: false
                        },
                        {
                            label: 'RNN',
                            data: rnnData,
                            borderColor: '#1976d2',
                            backgroundColor: 'rgba(25, 118, 210, 0.1)',
                            borderDash: [5, 5],
                            fill: false
                        },
                        {
                            label: 'LSTM',
                            data: lstmData,
                            borderColor: '#388e3c',
                            backgroundColor: 'rgba(56, 142, 60, 0.1)',
                            borderDash: [5, 5],
                            fill: false
                        },
                        {
                            label: 'GRU',
                            data: gruData,
                            borderColor: '#f57c00',
                            backgroundColor: 'rgba(245, 124, 0, 0.1)',
                            borderDash: [5, 5],
                            fill: false
                        }
                    ]
                },
                options: {
                    responsive: true,
                    plugins: {
                        title: {
                            display: true,
                            text: 'Model Predictions vs Actual Temperature'
                        },
                        legend: {
                            position: 'bottom'
                        }
                    },
                    scales: {
                        y: {
                            title: {
                                display: true,
                                text: 'Temperature (°C)'
                            }
                        },
                        x: {
                            title: {
                                display: true,
                                text: 'Time'
                            }
                        }
                    }
                }
            });
        }
        
        function forceUpdate() {
            document.getElementById('systemStatus').innerHTML = 
                '<div class="status status-warning">⏳ Forcing update...</div>';
            
            fetch('/api/force_update')
                .then(r => r.json())
                .then(() => {
                    setTimeout(() => {
                        updateDashboard();
                        document.getElementById('systemStatus').innerHTML = 
                            '<div class="status status-success">✅ Update completed!</div>';
                    }, 2000);
                });
        }
        
        // Initial load
        updateDashboard();
        // Auto-refresh every 30 seconds
        setInterval(updateDashboard, 30000);
        // Update refresh time every second
        setInterval(() => {
            document.getElementById('lastRefresh').textContent = new Date().toLocaleTimeString();
        }, 1000);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return HTML_PAGE

@app.route('/api/current_weather')
def get_current_weather():
    weather_entry = weather_manager.fetch_current_weather()
    if weather_entry:
        weather_entry['datetime'] = weather_entry['datetime'].strftime("%Y-%m-%d %H:%M:%S")
        return jsonify(weather_entry)
    return jsonify({'error': 'No weather data available'}), 500

@app.route('/api/predictions')
def get_predictions():
    return jsonify(predictions_history[-50:] if predictions_history else [])

@app.route('/api/evaluation')
def get_evaluation():
    if not predictions_history:
        return jsonify({})
    
    evaluation = {}
    for model_name in ['RNN', 'LSTM', 'GRU']:
        errors = []
        actuals = []
        
        for entry in predictions_history:
            if model_name in entry:
                errors.append(entry[model_name]['error'])
                actuals.append(entry[model_name]['actual'])
        
        if errors:
            evaluation[model_name] = {
                'mae': round(np.mean(errors), 2),
                'accuracy': round(100 * (1 - np.mean(errors) / np.mean(actuals)), 1) if np.mean(actuals) != 0 else 0,
                'total_predictions': len(errors)
            }
    
    return jsonify(evaluation)

@app.route('/api/force_update')
def force_update():
    update_weather_and_predict()
    return jsonify({'status': 'Update triggered successfully'})

@app.route('/api/weather_history')
def get_weather_history():
    df = weather_manager.get_dataframe()
    if df.empty:
        return jsonify([])
    
    history = df.tail(100).to_dict('records')
    for entry in history:
        entry['datetime'] = entry['datetime'].strftime("%Y-%m-%d %H:%M:%S")
    
    return jsonify(history)

@app.route('/api/model_info')
def get_model_info():
    if not model_predictor.models_loaded:
        return jsonify({'error': 'Models not loaded'}), 400
    
    info = {}
    for model_name, predictor in model_predictor.models.items():
        try:
            info[model_name] = predictor.get_model_info()
        except:
            info[model_name] = {'status': 'loaded'}
    
    return jsonify(info)
def init_app():
    print("=" * 60)
    print("🚀 Starting Weather Prediction Dashboard")
    print("=" * 60)
    print(f"📍 City: {CITY_NAME}")
    print(f"⏱️ Update Interval: {UPDATE_INTERVAL} minutes")
    print(f"🔑 API Key: {'Set' if API_KEY != 'YOUR_OPENWEATHERMAP_API_KEY' else 'NOT SET - Please update app.py'}")
    print("-" * 60)
    
    # Load models
    print("\n📦 Loading machine learning models...")
    if model_predictor.load_models():
        print("✅ Models loaded successfully!")
    else:
        print("❌ Failed to load models. Check if model files exist in 'pretrained/' folder:")
        print("   - pretrained/vanilla_rnn_weather.pth")
        print("   - pretrained/lstm_weather.pth")
        print("   - pretrained/gru_weather.pth")
        print("\n⚠️ The app will start but predictions won't work without models.")
    
    print("-" * 60)
    
    print("⚡ Bootstrapping initial weather history...")
    
    # Try to fetch actual weather data first
    weather_entry = weather_manager.fetch_current_weather()
    if weather_entry:
        weather_manager.add_weather_data(weather_entry)
        print(f"✅ Fetched current weather: {weather_entry['temp']}°C")
        
        # Generate 6 synthetic previous days based on current weather
        base_temp = weather_entry['temp']
        base_humidity = weather_entry['humidity']
        base_windspeed = weather_entry['windspeed']
        base_cloudcover = weather_entry['cloudcover']
        
        for i in range(1, 7):
            synthetic_entry = {
                'datetime': weather_entry['datetime'] - timedelta(days=i),
                'temp': round(base_temp + np.random.uniform(-5, 5), 1),
                'humidity': round(max(20, min(95, base_humidity + np.random.uniform(-20, 20))), 1),
                'precip': round(np.random.uniform(0, 3) if np.random.random() > 0.7 else 0, 1),
                'windspeed': round(max(0, min(25, base_windspeed + np.random.uniform(-4, 4))), 1),
                'cloudcover': round(max(0, min(100, base_cloudcover + np.random.uniform(-30, 30))), 0)
            }
            weather_manager.add_weather_data(synthetic_entry)
        
        print(f"✅ Generated 6 synthetic historical days")
    else:
        # If API fails, create entirely synthetic data for 7 days
        print("⚠️ API fetch failed, creating synthetic dataset")
        current_time = datetime.now()
        
        for i in range(7):
            # Generate Ankara-like weather (moderate climate)
            synthetic_entry = {
                'datetime': current_time - timedelta(days=(6-i)),
                'temp': round(np.random.uniform(5, 25), 1),  # Ankara typical range
                'humidity': round(np.random.uniform(40, 80), 1),
                'precip': round(np.random.uniform(0, 2) if np.random.random() > 0.8 else 0, 1),
                'windspeed': round(np.random.uniform(1, 10), 1),
                'cloudcover': round(np.random.uniform(20, 70), 0)
            }
            weather_manager.add_weather_data(synthetic_entry)
        
        print(f"✅ Created 7 synthetic days for Ankara")
    
    print(f"📊 Total initial weather points: {len(weather_manager.data)}")
    print("-" * 60)
    
    # Start scheduler in background thread
    thread = threading.Thread(target=schedule_updater, daemon=True)
    thread.start()
    
    print("🌐 Dashboard ready at: http://localhost:5000")
    print("=" * 60)

    update_weather_and_predict()
    
if __name__ == '__main__':
    init_app()
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)