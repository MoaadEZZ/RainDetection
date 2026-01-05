import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- 1. CHARGEMENT DES DONNEES ---
df2 = pd.read_parquet("datasets/weather_filtered.parquet")
df2['datetime'] = pd.to_datetime(df2['datetime'])
df2 = df2.sort_values('datetime').reset_index(drop=True)

# Filtrage sur Ankara
if 'name' in df2.columns:
    df_ankara = df2[df2['name'] == 'ankara'].copy()
else:
    df_ankara = df2.copy()

features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
target_feature = 'temp'
df_ankara[features] = df_ankara[features].fillna(method='ffill')

# --- 2. PRÉPARATION DES SÉQUENCES ---
def create_sequences(data, sequence_length, target_col):
    sequences = []
    targets = []
    for i in range(len(data) - sequence_length):
        seq = data[i:i + sequence_length]
        target = data[i + sequence_length, target_col]
        sequences.append(seq)
        targets.append(target)
    return np.array(sequences), np.array(targets)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(df_ankara[features])

sequence_length = 7 
target_idx = list(features).index(target_feature)
X, y = create_sequences(scaled_data, sequence_length, target_idx)

split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)

# --- 3. ARCHITECTURE LSTM ---
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # On remplace nn.RNN par nn.LSTM
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialisation de h0 (hidden state) ET c0 (cell state)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # Le LSTM prend le tuple (h0, c0)
        out, _ = self.lstm(x, (h0, c0))
        
        # On prend la sortie du dernier pas de temps
        out = self.fc(out[:, -1, :])
        return out

# --- 4. ENTRAÎNEMENT ---
input_size = len(features)
hidden_size = 64
output_size = 1
num_layers = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMModel(input_size, hidden_size, output_size, num_layers).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("\nTraining LSTM Model...")
model.train()
for epoch in range(100):
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if (epoch + 1) % 20 == 0:
        print(f'Epoch [{epoch+1}/100], Loss: {loss.item():.4f}')

# --- 5. ÉVALUATION ET PRÉDICTION ---
model.eval()
with torch.no_grad():
    predictions = model(X_test_tensor.to(device)).cpu().numpy()

# Dénormalisation
dummy = np.zeros((len(predictions), len(features)))
dummy[:, target_idx] = predictions.flatten()
predictions_denorm = scaler.inverse_transform(dummy)[:, target_idx]

dummy[:, target_idx] = y_test.flatten()
actual_denorm = scaler.inverse_transform(dummy)[:, target_idx]

print(f"\nLSTM Performance:")
print(f"MAE: {mean_absolute_error(actual_denorm, predictions_denorm):.2f}")
print(f"R² Score: {r2_score(actual_denorm, predictions_denorm):.4f}")

# Sauvegarde
torch.save(model.state_dict(), 'pretrained/lstm_weather.pth')
print("\nModèle LSTM sauvegardé sous 'pretrained/lstm_weather.pth'")