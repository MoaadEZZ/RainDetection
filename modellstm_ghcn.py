"""import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df2 = pd.read_parquet("datasets/stations_processed/all_stations_combined.parquet")
print(f"Dataset shape: {df2.shape}")
print(f"Date range: {df2['date'].min()} to {df2['date'].max()}")

df2['date'] = pd.to_datetime(df2['date'])
df2 = df2.sort_values(['STATION_NAME', 'date']).reset_index(drop=True)

station_mapping = {
    station: idx + 1
    for idx, station in enumerate(sorted(df2['STATION_NAME'].unique()))
}

features = ['station_code', 'YEAR', 'MONTH', 'DAY', 'TMAX', 'TMIN', 'temp', 'precip']
target_feature = 'precip'

print(f"\nFilling NaN values...")
for station in df2['STATION_NAME'].unique():
    station_mask = df2['STATION_NAME'] == station
    df2.loc[station_mask, features] = df2.loc[station_mask, features].ffill().bfill()
    
    for col in features:
        station_col_data = df2.loc[station_mask, col]
        if station_col_data.isna().any():
            col_median = station_col_data.median()
            if pd.isna(col_median):
                col_median = df2[col].median()
            df2.loc[station_mask, col] = station_col_data.fillna(col_median)

for station in df2['STATION_NAME'].unique():
    station_mask = df2['STATION_NAME'] == station
    df2.loc[station_mask, features] = df2.loc[station_mask, features].fillna(method='ffill').fillna(method='bfill')

def create_sequences_per_station(df, features, target_feature, sequence_length):
    X_all, y_all = [], []
    target_idx = features.index(target_feature)

    for station_code, group in df.groupby('station_code'):
        group = group.sort_values(['YEAR', 'MONTH', 'DAY'])
        data = group[features].values
        
        for i in range(len(data) - sequence_length):
            X_all.append(data[i:i + sequence_length])
            y_all.append(data[i + sequence_length, target_idx])
    
    return np.array(X_all), np.array(y_all)

sequence_length = 7
print(f"\nCreating sequences with length {sequence_length}...")
X, y = create_sequences_per_station(df2, features, target_feature, sequence_length)
print(f"Created {len(X)} sequences")

print(f"\nScaling data...")

station_id_idx = 0
numeric_features_idx = list(range(1, len(features)))

X_station_ids = X[:, :, station_id_idx]
X_numeric = X[:, :, numeric_features_idx]

X_numeric_reshaped = X_numeric.reshape(-1, X_numeric.shape[2])

scaler_X = StandardScaler()
X_numeric_scaled = scaler_X.fit_transform(X_numeric_reshaped).reshape(X_numeric.shape)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

X_scaled = np.zeros((X.shape[0], X.shape[1], len(features)))
X_scaled[:, :, station_id_idx] = X_station_ids
X_scaled[:, :, numeric_features_idx] = X_numeric_scaled

print(f"X_scaled shape: {X_scaled.shape}")
print(f"y_scaled shape: {y_scaled.shape}")

split_idx = int(0.8 * len(X_scaled))
X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
y_train, y_test = y_scaled[:split_idx], y_scaled[split_idx:]

print(f"\nTrain samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), 
                          batch_size=32, shuffle=True)

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2):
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

input_size = len(features)
hidden_size = 128
output_size = 1
num_layers = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

model = LSTMModel(input_size, hidden_size, output_size, num_layers).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nTraining LSTM Model...")
model.train()
train_losses = []

for epoch in range(150):
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(train_loader)
    train_losses.append(avg_loss)
    
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/150], Loss: {avg_loss:.4f}')

print(f"\nEvaluating model...")
model.eval()

with torch.no_grad():
    predictions_scaled = model(X_test_tensor.to(device)).cpu().numpy()

predictions_denorm = scaler_y.inverse_transform(predictions_scaled).flatten()

actual_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae = mean_absolute_error(actual_denorm, predictions_denorm)
rmse = np.sqrt(mean_squared_error(actual_denorm, predictions_denorm))
r2 = r2_score(actual_denorm, predictions_denorm)

print(f"\n✅ Model Performance:")
print(f"   MAE:  {mae:.2f}°C")
print(f"   RMSE: {rmse:.2f}°C")
print(f"   R²:   {r2:.4f}")

torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'features': features,
    'station_mapping': station_mapping,
    'sequence_length': sequence_length,
    'input_size': input_size,
    'hidden_size': hidden_size,
    'num_layers': num_layers,
    'performance': {'mae': mae, 'rmse': rmse, 'r2': r2}
}, 'lstm_weather.pth')

print(f"\nModel saved to 'lstm_weather.pth'")

def predict_temperature(model, station_id, historical_data, sequence_length, device='cpu'):
    model.eval()
    
    if len(historical_data) < sequence_length:
        raise ValueError(f"Need at least {sequence_length} days of historical data")
    
    input_sequence = historical_data[-sequence_length:]
    input_tensor = torch.FloatTensor(input_sequence).unsqueeze(0).to(device)
    
    with torch.no_grad():
        prediction_scaled = model(input_tensor).cpu().numpy()[0, 0]
    prediction = scaler_y.inverse_transform([[prediction_scaled]])[0, 0]
    
    return prediction"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# --- 1. LOAD AND PREPARE DATA ---
print("Loading dataset...")
df2 = pd.read_parquet("datasets/stations_processed/all_stations_combined.parquet")
print(f"Dataset shape: {df2.shape}")
print(f"Date range: {df2['date'].min()} to {df2['date'].max()}")

df2['date'] = pd.to_datetime(df2['date'])
df2 = df2.sort_values(['STATION_NAME', 'date']).reset_index(drop=True)

# Create station mapping
station_mapping = {
    station: idx + 1
    for idx, station in enumerate(sorted(df2['STATION_NAME'].unique()))
}
df2['station_code'] = df2['STATION_NAME'].map(station_mapping)
print(f"\nStations: {list(station_mapping.keys())}")

# Convert precipitation if needed (might be in tenths of mm)
if 'precip' in df2.columns and df2['precip'].max() > 1000:  # Unlikely > 1000 mm in one day
    df2['precip'] = df2['precip'] / 10.0  # Convert to mm

print("After conversion:")
print(f"  TMAX range: {df2['TMAX'].min():.1f} to {df2['TMAX'].max():.1f} °C")
print(f"  TMIN range: {df2['TMIN'].min():.1f} to {df2['TMIN'].max():.1f} °C")
print(f"  temp range: {df2['temp'].min():.1f} to {df2['temp'].max():.1f} °C")
print(f"  precip range: {df2['precip'].min():.1f} to {df2['precip'].max():.1f} mm")

# --- 3. CHOOSE TARGET: PRECIPITATION OR TEMPERATURE ---
# UNCOMMENT ONE OF THESE:
# target_feature = 'precip'  # Predict precipitation
target_feature = 'temp'      # Predict temperature

features = ['station_code', 'YEAR', 'MONTH', 'DAY', 'TMAX', 'TMIN', 'temp', 'precip']
print(f"\nTarget feature: {target_feature}")

# --- 4. IMPROVED DATA CLEANING ---
print(f"\nCleaning data...")

# Check initial NaN
print("Initial NaN count:")
print(df2[features].isna().sum())

# Modern pandas syntax for filling NaN
for station in df2['STATION_NAME'].unique():
    station_mask = df2['STATION_NAME'] == station
    
    # Forward fill, then backward fill
    df2.loc[station_mask, features] = df2.loc[station_mask, features].ffill().bfill()
    
    # Handle any remaining NaN with median
    for col in features:
        station_col_data = df2.loc[station_mask, col]
        if station_col_data.isna().any():
            # Use station-specific median first
            station_median = df2.loc[station_mask, col].median()
            if pd.isna(station_median):
                # Fall back to global median
                station_median = df2[col].median()
            df2.loc[station_mask, col] = station_col_data.fillna(station_median)

# Remove any remaining NaN rows
initial_rows = len(df2)
df2 = df2.dropna(subset=features)
rows_removed = initial_rows - len(df2)
if rows_removed > 0:
    print(f"Removed {rows_removed} rows with NaN")

print(f"\nFinal dataset shape: {df2.shape}")

# --- 5. CREATE SEQUENCES (FIXED) ---
def create_sequences_per_station(df, features, target_feature, sequence_length):
    X_all, y_all = [], []
    
    # Get target index
    if target_feature not in features:
        raise ValueError(f"Target feature '{target_feature}' not in features list")
    target_idx = features.index(target_feature)

    for station_code, group in df.groupby('station_code'):
        group = group.sort_values(['YEAR', 'MONTH', 'DAY'])
        data = group[features].values
        
        # Skip if not enough data
        if len(data) <= sequence_length:
            continue
            
        for i in range(len(data) - sequence_length):
            X_all.append(data[i:i + sequence_length])
            y_all.append(data[i + sequence_length, target_idx])
    
    X_array = np.array(X_all)
    y_array = np.array(y_all)
    
    # Validate no NaN
    if np.isnan(X_array).any() or np.isnan(y_array).any():
        print("ERROR: NaN found in sequences!")
        valid_mask = ~np.isnan(X_array).any(axis=(1, 2)) & ~np.isnan(y_array)
        X_array = X_array[valid_mask]
        y_array = y_array[valid_mask]
        print(f"  Removed {len(valid_mask) - len(X_array)} sequences")
    
    return X_array, y_array

sequence_length = 30  # Increased for better context
print(f"\nCreating sequences with length {sequence_length}...")
X, y = create_sequences_per_station(df2, features, target_feature, sequence_length)
print(f"Created {len(X)} sequences")

# --- 6. SCALE DATA ---
print(f"\nScaling data...")

station_id_idx = 0
numeric_features_idx = list(range(1, len(features)))

X_station_ids = X[:, :, station_id_idx]
X_numeric = X[:, :, numeric_features_idx]

# Reshape and scale numeric features
X_numeric_reshaped = X_numeric.reshape(-1, X_numeric.shape[2])
scaler_X = StandardScaler()
X_numeric_scaled = scaler_X.fit_transform(X_numeric_reshaped).reshape(X_numeric.shape)

# Scale target
scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

# Combine back with station IDs
X_scaled = np.zeros((X.shape[0], X.shape[1], len(features)))
X_scaled[:, :, station_id_idx] = X_station_ids
X_scaled[:, :, numeric_features_idx] = X_numeric_scaled

print(f"X_scaled shape: {X_scaled.shape}")
print(f"y_scaled shape: {y_scaled.shape}")

# --- 7. SPLIT DATA WITH VALIDATION SET ---
print(f"\nSplitting data...")
train_size = int(0.7 * len(X_scaled))
val_size = int(0.15 * len(X_scaled))
test_size = len(X_scaled) - train_size - val_size

X_train = X_scaled[:train_size]
X_val = X_scaled[train_size:train_size + val_size]
X_test = X_scaled[train_size + val_size:]

y_train = y_scaled[:train_size]
y_val = y_scaled[train_size:train_size + val_size]
y_test = y_scaled[train_size + val_size:]

print(f"Train samples: {len(X_train)} ({len(X_train)/len(X_scaled)*100:.1f}%)")
print(f"Validation samples: {len(X_val)} ({len(X_val)/len(X_scaled)*100:.1f}%)")
print(f"Test samples: {len(X_test)} ({len(X_test)/len(X_scaled)*100:.1f}%)")

# --- 8. IMPROVED LSTM MODEL ---
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out

# --- 9. TRAINING WITH EARLY STOPPING ---
input_size = len(features)
hidden_size = 128
output_size = 1
num_layers = 2
dropout = 0.3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

model = LSTMModel(input_size, hidden_size, output_size, num_layers, dropout).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# Prepare data loaders
train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1))
val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val).unsqueeze(1))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print("\nTraining LSTM Model...")
train_losses, val_losses = [], []
best_val_loss = float('inf')
patience_counter = 0
patience_limit = 15

for epoch in range(200):
    # Training
    model.train()
    train_loss = 0.0
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item()
    
    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    # Early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model.state_dict(), f'pretrained/best_lstm_{target_feature}.pth')
    else:
        patience_counter += 1
    
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/200], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
    
    if patience_counter >= patience_limit:
        print(f'Early stopping at epoch {epoch+1}')
        break

# Load best model
model.load_state_dict(torch.load(f'pretrained/best_lstm_{target_feature}.pth'))

# --- 10. EVALUATION ---
print(f"\nEvaluating model...")
model.eval()

X_test_tensor = torch.FloatTensor(X_test).to(device)
with torch.no_grad():
    predictions_scaled = model(X_test_tensor).cpu().numpy()

# Inverse scaling
predictions_denorm = scaler_y.inverse_transform(predictions_scaled).flatten()
actual_denorm = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

# Calculate metrics
mae = mean_absolute_error(actual_denorm, predictions_denorm)
rmse = np.sqrt(mean_squared_error(actual_denorm, predictions_denorm))
r2 = r2_score(actual_denorm, predictions_denorm)

print(f"\nModel Performance on Test Set:")
print(f"   MAE:  {mae:.4f}")
print(f"   RMSE: {rmse:.4f}")
print(f"   R²:   {r2:.4f}")

# Unit based on target
if target_feature == 'temp':
    print(f"   MAE:  {mae:.2f}°C")
    print(f"   RMSE: {rmse:.2f}°C")
elif target_feature == 'precip':
    print(f"   MAE:  {mae:.2f} mm")
    print(f"   RMSE: {rmse:.2f} mm")

# --- 11. VISUALIZATION ---
plt.figure(figsize=(15, 5))

# Plot 1: Predictions vs Actual
plt.subplot(1, 3, 1)
plt.scatter(actual_denorm, predictions_denorm, alpha=0.5, s=10)
plt.plot([actual_denorm.min(), actual_denorm.max()], 
         [actual_denorm.min(), actual_denorm.max()], 'r--', lw=2)
plt.xlabel(f'Actual {target_feature}')
plt.ylabel(f'Predicted {target_feature}')
plt.title(f'{target_feature.capitalize()} Predictions\nR² = {r2:.3f}')
plt.grid(True, alpha=0.3)

# Plot 2: Training history
plt.subplot(1, 3, 2)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training History')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Sample predictions
plt.subplot(1, 3, 3)
n_plot = min(100, len(actual_denorm))
plt.plot(range(n_plot), actual_denorm[:n_plot], 'b-', label='Actual', alpha=0.7, linewidth=2)
plt.plot(range(n_plot), predictions_denorm[:n_plot], 'r-', label='Predicted', alpha=0.7, linewidth=1)
plt.xlabel('Test Sample')
plt.ylabel(target_feature)
plt.title(f'First {n_plot} Test Samples')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'lstm_{target_feature}_results.png', dpi=150, bbox_inches='tight')
plt.show()

# --- 12. SAVE MODEL ---
torch.save({
    'model_state_dict': model.state_dict(),
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'features': features,
    'target_feature': target_feature,
    'station_mapping': station_mapping,
    'sequence_length': sequence_length,
    'performance': {'mae': mae, 'rmse': rmse, 'r2': r2},
    'temperature_conversion': 'values_were_converted_from_tenths_to_actual_units'
}, f'pretrained/lstm_{target_feature}_model.pth')

print(f"\nModel saved to 'pretrained/lstm_{target_feature}_model.pth'")
print(f"Training complete for {target_feature} prediction!")