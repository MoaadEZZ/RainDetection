import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. CHARGEMENT ET PRÉPARATION ---
df2 = pd.read_parquet("/datasets/weather_filtered.parquet")
df2['datetime'] = pd.to_datetime(df2['datetime'])
df2 = df2.sort_values('datetime').reset_index(drop=True)

# Filtrage sur Ankara
df_ankara = df2[df2['name'] == 'ankara'].copy() if 'name' in df2.columns else df2.copy()

# SARIMA est un modèle univarié (on utilise seulement la température)
# On définit l'index sur la date pour la gestion temporelle
df_ankara.set_index('datetime', inplace=True)
series = df_ankara['temp'].fillna(method='ffill')

# Split Train/Test (80/20)
train_size = int(len(series) * 0.8)
train, test = series[0:train_size], series[train_size:len(series)]

# --- 2. DÉFINITION ET ENTRAÎNEMENT DU MODÈLE SARIMA ---
# Paramètres (p, d, q) x (P, D, Q, s)
# p,d,q : partie AR, Différenciation, MA
# P,D,Q,s : partie Saisonnière (s=7 pour une saisonnalité hebdomadaire)
print("Entraînement du modèle SARIMA en cours...")
model = SARIMAX(train, 
                order=(1, 1, 1), 
                seasonal_order=(1, 1, 1, 7),
                enforce_stationarity=False,
                enforce_invertibility=False)

model_fit = model.fit(disp=False)

# --- 3. PRÉDICTIONS ---
# On prédit sur la longueur du test set
predictions = model_fit.get_forecast(steps=len(test))
pred_mean = predictions.predicted_mean

# --- 4. ÉVALUATION ---
mae = mean_absolute_error(test, pred_mean)
r2 = r2_score(test, pred_mean)

print(f"\nPerformances SARIMA :")
print(f"MAE : {mae:.2f}°C")
print(f"R² Score : {r2:.4f}")

# --- 5. VISUALISATION ---
plt.figure(figsize=(15, 6))
plt.plot(train.index[-100:], train[-100:], label='Historique (Fin)')
plt.plot(test.index, test, label='Réel', color='blue', alpha=0.6)
plt.plot(test.index, pred_mean, label='Prédiction SARIMA', color='red', linestyle='--')
plt.title('SARIMA : Température Réelle vs Prédiction')
plt.legend()
plt.grid(True)
plt.show()

# --- 6. PRÉDICTION FUTURE (7 prochains jours) ---
future_forecast = model_fit.get_forecast(steps=len(test)+7)
future_days = future_forecast.predicted_mean[-7:]

print("\nPrévisions SARIMA pour les 7 prochains jours :")
for i, temp in enumerate(future_days, 1):
    print(f"Jour +{i} : {temp:.1f}°C")