import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings('ignore')

class VanillaRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(VanillaRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.rnn(x, h0)
        out = self.fc(out[:, -1, :])
        return out

class RNN_WeatherPredictor:
    def __init__(self, model_path='pretrained/vanilla_rnn_weather.pth'):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
        self.target_feature = 'temp'
        self.sequence_length = 7
        self.input_size = len(self.features)
        self.hidden_size = 64
        self.output_size = 1
        self.num_layers = 2
        
        self.model = None
        self.scaler = StandardScaler()
        
        self.load_model()
        
    def load_model(self):
        print(f"🔧 Loading model from: {self.model_path}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self.model = VanillaRNN(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
            num_layers=self.num_layers
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        
        print(f"Model loaded successfully")
        print(f"   Device: {self.device}")
        print(f"   Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def prepare_scaler(self, data):
        if self.features:
            self.scaler.fit(data[self.features])
            print("Scaler fitted with data")
        else:
            print("No features specified for scaler")
    
    def set_scaler(self, scaler):
        self.scaler = scaler
        print("Scaler set")
    
    def create_sequence(self, data):
        if len(data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} days of data")
        
        recent_data = data.tail(self.sequence_length)
        scaled_data = self.scaler.transform(recent_data[self.features])
        
        return scaled_data
    
    def predict_next_day(self, sequence):
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        input_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            prediction_scaled = self.model(input_tensor).cpu().numpy().flatten()[0]
        
        dummy_array = np.zeros((1, len(self.features)))
        dummy_array[0, self.features.index(self.target_feature)] = prediction_scaled
        prediction = self.scaler.inverse_transform(dummy_array)[0, self.features.index(self.target_feature)]
        
        return prediction
    
    def predict_multiple_days(self, initial_sequence, days_ahead=7):
        predictions = []
        current_seq = initial_sequence.copy()
        
        for _ in range(days_ahead):
            pred_scaled = self.predict_next_day(current_seq)
            
            input_tensor = torch.FloatTensor(current_seq).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred_scaled_value = self.model(input_tensor).cpu().numpy().flatten()[0]
            
            predictions.append(pred_scaled)
            
            new_day = current_seq[-1].copy()
            new_day[self.features.index(self.target_feature)] = pred_scaled_value
            current_seq = np.vstack([current_seq[1:], new_day])
        
        return predictions
    
    def get_model_info(self):
        info = {
            'model_path': self.model_path,
            'device': str(self.device),
            'features': self.features,
            'target_feature': self.target_feature,
            'sequence_length': self.sequence_length,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }
        return info

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

class LSTMWeatherPredictor:
    """
    Main class for loading and using the pretrained LSTM weather prediction model
    """
    def __init__(self, model_path='pretrained/lstm_weather.pth'):
        """
        Initialize the LSTM weather predictor
        
        Args:
            model_path: Path to the saved model weights
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Default parameters (must match training)
        self.features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
        self.target_feature = 'temp'
        self.sequence_length = 7
        self.input_size = len(self.features)
        self.hidden_size = 64
        self.output_size = 1
        self.num_layers = 2
        
        # Initialize model and scaler
        self.model = None
        self.scaler = StandardScaler()
        
        # Load model
        self.load_model()
        
    def load_model(self):
        """Load the pretrained LSTM model"""
        print(f"🔧 Loading LSTM model from: {self.model_path}")
        
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Initialize model
        self.model = LSTMModel(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            output_size=self.output_size,
            num_layers=self.num_layers
        ).to(self.device)
        
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
        
        print(f"LSTM model loaded successfully")
        print(f"   Device: {self.device}")
        print(f"   Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
    def prepare_scaler(self, data):
        if self.features:
            self.scaler.fit(data[self.features])
            print("Scaler fitted with data")
        else:
            print("No features specified for scaler")
    
    def set_scaler(self, scaler):
        self.scaler = scaler
        print("Scaler set")
    
    def create_sequence(self, data):
        if len(data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} days of data")
        
        recent_data = data.tail(self.sequence_length)
        
        scaled_data = self.scaler.transform(recent_data[self.features])
        
        return scaled_data
    
    def predict_next_day(self, sequence):
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        input_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        with torch.no_grad():
            prediction_scaled = self.model(input_tensor).cpu().numpy().flatten()[0]
        
        dummy_array = np.zeros((1, len(self.features)))
        dummy_array[0, self.features.index(self.target_feature)] = prediction_scaled
        prediction = self.scaler.inverse_transform(dummy_array)[0, self.features.index(self.target_feature)]
        
        return prediction
    
    def predict_multiple_days(self, initial_sequence, days_ahead=7):
        predictions = []
        current_seq = initial_sequence.copy()
        
        for _ in range(days_ahead):
            pred_temp = self.predict_next_day(current_seq)
            predictions.append(pred_temp)
            
            input_tensor = torch.FloatTensor(current_seq).unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred_scaled_value = self.model(input_tensor).cpu().numpy().flatten()[0]
            
            new_day = current_seq[-1].copy()
            new_day[self.features.index(self.target_feature)] = pred_scaled_value
            current_seq = np.vstack([current_seq[1:], new_day])
        
        return predictions
    
    def evaluate_on_data(self, data):
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        predictions = []
        actuals = []
        
        for i in range(len(data) - self.sequence_length):
            sequence_data = data.iloc[i:i+self.sequence_length]
            sequence = self.scaler.transform(sequence_data)
            
            prediction = self.predict_next_day(sequence)
            predictions.append(prediction)
            
            actual = data.iloc[i+self.sequence_length][self.target_feature]
            actuals.append(actual)
        
        mae = mean_absolute_error(actuals, predictions)
        rmse = np.sqrt(mean_squared_error(actuals, predictions))
        r2 = r2_score(actuals, predictions)
        
        return {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'predictions': predictions,
            'actuals': actuals
        }
    
    def get_model_info(self):
        info = {
            'model_type': 'LSTM',
            'model_path': self.model_path,
            'device': str(self.device),
            'features': self.features,
            'target_feature': self.target_feature,
            'sequence_length': self.sequence_length,
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'parameters': sum(p.numel() for p in self.model.parameters()) if self.model else 0
        }
        return info
    
class GRUModel(nn.Module):
            def __init__(self, input_size, hidden_size, output_size, num_layers=1):
                super(GRUModel, self).__init__()
                self.hidden_size = hidden_size
                self.num_layers = num_layers
                self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
                self.fc = nn.Linear(hidden_size, output_size)
            
            def forward(self, x):
                h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
                out, _ = self.gru(x, h0)
                out = self.fc(out[:, -1, :])
                return out
    
class GRUTemperaturePredictor:
    def __init__(self, model_path='pretrained/gru_weather.pth', 
                 data_path='datasets/weather_filtered.parquet'):
        self.model_path = model_path
        self.data_path = data_path
        self.features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
        self.sequence_length = 7
        self.target_feature = 'temp'
        
        # Model parameters (must match training)
        self.input_size = len(self.features)
        self.hidden_size = 64
        self.output_size = 1
        self.num_layers = 2
        
        self.model = None
        self.device = None
        self.scaler = None
        self.df_ankara = None
        
        self._load_all()
    
    def _load_all(self):
        self._load_device()
        self._load_data_and_scaler()
        self._load_model()
        print(f"✓ GRUTemperaturePredictor initialized successfully")
        print(f"  Device: {self.device}")
        print(f"  Features: {self.features}")
        print(f"  Sequence length: {self.sequence_length}")
    
    def _load_device(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def _load_data_and_scaler(self):
        df = pd.read_parquet(self.data_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)
        
        if 'name' in df.columns:
            self.df_ankara = df[df['name'] == 'ankara'].copy()
        else:
            self.df_ankara = df.copy()
        self.df_ankara[self.features] = self.df_ankara[self.features].fillna(method='ffill')
        
        self.scaler = StandardScaler()
        self.scaler.fit(self.df_ankara[self.features])
    
    def _load_model(self):
        self.model = GRUModel(self.input_size, self.hidden_size, 
                             self.output_size, self.num_layers).to(self.device)
        
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()
    
    def get_last_n_days(self, n_days=7, return_df=False):
        if n_days > len(self.df_ankara):
            raise ValueError(f"Requested {n_days} days but only {len(self.df_ankara)} available")
        
        last_n = self.df_ankara.tail(n_days)
        
        if return_df:
            return last_n[['datetime'] + self.features]
        else:
            return last_n[self.features].values
    
    def prepare_input_sequence(self, data_sequence):
        if len(data_sequence) != self.sequence_length:
            raise ValueError(f"Need exactly {self.sequence_length} days, got {len(data_sequence)}")
        
        if isinstance(data_sequence, np.ndarray):
            data_df = pd.DataFrame(data_sequence, columns=self.features)
        else:
            data_df = data_sequence[self.features] if hasattr(data_sequence, 'columns') else pd.DataFrame(data_sequence)
        
        scaled_data = self.scaler.transform(data_df[self.features])
        input_tensor = torch.FloatTensor(scaled_data).unsqueeze(0)
        
        return input_tensor
    
    def predict_next_day(self, input_tensor=None):
        if input_tensor is None:
            last_7_days = self.get_last_n_days(n_days=self.sequence_length)
            input_tensor = self.prepare_input_sequence(last_7_days)
        
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            prediction = self.model(input_tensor).cpu().numpy()
        
        target_idx = self.features.index(self.target_feature)
        dummy = np.zeros((1, len(self.features)))
        dummy[0, target_idx] = prediction.flatten()[0]
        prediction_denorm = self.scaler.inverse_transform(dummy)[0, target_idx]
        
        return prediction_denorm
    
    def predict_next_n_days(self, n_days=3, initial_data=None):
        if initial_data is None:
            current_sequence = self.get_last_n_days(n_days=self.sequence_length)
            last_date = self.df_ankara['datetime'].iloc[-1]
        else:
            current_sequence = initial_data
            last_date = None
        
        predictions = []
        
        for day in range(n_days):
            input_tensor = self.prepare_input_sequence(current_sequence)
            
            pred_temp = self.predict_next_day(input_tensor)
            predictions.append(pred_temp)
            new_row = current_sequence[-1].copy() if hasattr(current_sequence[-1], 'copy') else current_sequence[-1].copy()
            new_row[self.features.index('temp')] = pred_temp
            
            current_sequence = np.vstack([current_sequence[1:], [new_row]])
        
        return predictions
    
    def predict_with_custom_data(self, custom_data):
        if isinstance(custom_data, dict):
            for feature in self.features:
                if feature not in custom_data:
                    raise ValueError(f"Missing feature: {feature}")
            
            data_array = np.array([[custom_data[feature] for feature in self.features]])
        elif isinstance(custom_data, pd.DataFrame):
            data_array = custom_data[self.features].values
        else:
            data_array = np.array(custom_data)
        
        if len(data_array) != self.sequence_length:
            raise ValueError(f"Need exactly {self.sequence_length} days of data")
        
        input_tensor = self.prepare_input_sequence(data_array)
        prediction = self.predict_next_day(input_tensor)
        
        return prediction
    
    def get_model_info(self):
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        info = {
            "model_type": "GRU",
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "output_size": self.output_size,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "device": str(self.device),
            "features": self.features,
            "target_feature": self.target_feature,
            "sequence_length": self.sequence_length
        }
        
        return info