import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. CHARGEMENT ET PRÉPARATION (Comme tes autres fichiers) ---
df2 = pd.read_parquet("/datasets/weather_filtered.parquet") #
df2['datetime'] = pd.to_datetime(df2['datetime'])
df2 = df2.sort_values('datetime').reset_index(drop=True)

# Filtrage sur Ankara
df_ankara = df2[df2['name'] == 'ankara'].copy() if 'name' in df2.columns else df2.copy()

# ARIMA travaille sur une seule variable (température)
df_ankara.set_index('datetime', inplace=True)
series = df_ankara['temp'].fillna(method='ffill')

# Split Train/Test (80% / 20%)
train_size = int(len(series) * 0.8)
train, test = series[0:train_size], series[train_size:len(series)]


print("Entraînement du modèle ARIMA en cours...")
model = ARIMA(train, order=(5, 1, 0))

model_fit = model.fit()

predictions = model_fit.get_forecast(steps=len(test))
pred_mean = predictions.predicted_mean

mae = mean_absolute_error(test, pred_mean)
r2 = r2_score(test, pred_mean)

print(f"\nPerformances ARIMA :")
print(f"MAE : {mae:.2f}°C")
print(f"R² Score : {r2:.4f}")

# --- 5. VISUALISATION ---
plt.figure(figsize=(15, 6))
plt.plot(test.index, test, label='Réel', color='blue', alpha=0.6)
plt.plot(test.index, pred_mean, label='Prédiction ARIMA', color='green', linestyle='--')
plt.title('ARIMA : Prédiction de la Température')
plt.legend()
plt.grid(True)
plt.show()

# --- 6. PRÉDICTION FUTURE (7 prochains jours) ---
future_forecast = model_fit.forecast(steps=7)

print("\nPrévisions ARIMA pour les 7 prochains jours :")
for i, temp in enumerate(future_forecast, 1):
    print(f"Jour +{i} : {temp:.1f}°C") #