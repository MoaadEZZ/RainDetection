import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

df2 = pd.read_parquet("datasets/weather_filtered.parquet")
print(f"Dataset shape: {df2.shape}")
print(f"Date range: {df2['datetime'].min()} to {df2['datetime'].max()}")

df2['datetime'] = pd.to_datetime(df2['datetime'])
df2 = df2.sort_values('datetime').reset_index(drop=True)

if 'name' in df2.columns:
    df_ankara = df2[df2['name'] == 'ankara'].copy()
else:
    df_ankara = df2.copy()

print(f"Ankara data shape: {df_ankara.shape}")

features = ['temp', 'humidity', 'precip', 'windspeed', 'cloudcover']
target_feature = 'temp'

print("\nMissing values:")
print(df_ankara[features].isnull().sum())

df_ankara[features] = df_ankara[features].fillna(method='ffill')

def create_sequences(data, sequence_length, target_col):
    """
    Create sequences for time series data
    """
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
X, y = create_sequences(scaled_data, sequence_length, 
                       list(features).index(target_feature))

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

split_idx = int(0.8 * len(X))
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Train set: {X_train.shape}, Test set: {X_test.shape}")

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)

batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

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

input_size = len(features)
hidden_size = 64
output_size = 1
num_layers = 2

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VanillaRNN(input_size, hidden_size, output_size, num_layers).to(device)

# Loss and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training function
def train_model(model, train_loader, criterion, optimizer, num_epochs=100):
    model.train()
    train_losses = []
    
    for epoch in range(num_epochs):
        total_loss = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}')
    
    return train_losses

print("\nTraining Vanilla RNN...")
train_losses = train_model(model, train_loader, criterion, optimizer, num_epochs=100)

plt.figure(figsize=(10, 5))
plt.plot(train_losses)
plt.title('Training Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.grid(True)
plt.show()

def evaluate_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        predictions = model(X_test_tensor).cpu().numpy()
    dummy_array = np.zeros((len(predictions), len(features)))
    dummy_array[:, list(features).index(target_feature)] = predictions.flatten()
    predictions_denorm = scaler.inverse_transform(dummy_array)[:, list(features).index(target_feature)]
    
    dummy_array[:, list(features).index(target_feature)] = y_test.flatten()
    y_test_denorm = scaler.inverse_transform(dummy_array)[:, list(features).index(target_feature)]
    
    return predictions_denorm, y_test_denorm

predictions, actual = evaluate_model(model, X_test, y_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

print(f"\nModel Performance on Test Set:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
plt.plot(actual, label='Actual Temperature', alpha=0.7)
plt.plot(predictions, label='Predicted Temperature', alpha=0.7)
plt.title('Temperature Predictions vs Actual')
plt.xlabel('Time Step')
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(actual, predictions, alpha=0.6)
plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
plt.title('Actual vs Predicted Scatter Plot')
plt.xlabel('Actual Temperature')
plt.ylabel('Predicted Temperature')
plt.grid(True)

plt.tight_layout()
plt.show()

def predict_future(model, last_sequence, days_ahead=7):
    """
    Predict multiple days into the future
    """
    model.eval()
    predictions = []
    current_seq = last_sequence.copy()
    
    with torch.no_grad():
        for _ in range(days_ahead):
            # Prepare input tensor
            input_tensor = torch.FloatTensor(current_seq).unsqueeze(0).to(device)
            
            # Get prediction
            pred = model(input_tensor).cpu().numpy().flatten()[0]
            predictions.append(pred)
            
            new_day = current_seq[-1].copy()
            new_day[list(features).index(target_feature)] = pred
            current_seq = np.vstack([current_seq[1:], new_day])
    
    return predictions

last_seq = X_test[-1]
future_days = 7
future_predictions = predict_future(model, last_seq, days_ahead=future_days)

dummy_array = np.zeros((future_days, len(features)))
dummy_array[:, list(features).index(target_feature)] = future_predictions
future_predictions_denorm = scaler.inverse_transform(dummy_array)[:, list(features).index(target_feature)]

print(f"\nFuture {future_days}-day temperature predictions:")
for i, temp in enumerate(future_predictions_denorm, 1):
    print(f"Day {i}: {temp:.1f}°C")

torch.save(model.state_dict(), 'pretrained/vanilla_rnn_weather.pth')
print("\nModel saved as 'pretrained/vanilla_rnn_weather.pth'")