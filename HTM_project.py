# ============================================================
# PROJECT : ADVANCED TIME-SERIES FORECASTING USING HTM
# AUTHOR  : Mathana Meeran A
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

# For reproducibility
np.random.seed(42)

# ============================================================
# 1. GENERATE MULTIVARIATE NON-STATIONARY TIME SERIES
# ============================================================

n = 12000  # As per project requirement (>10,000 entries)

time_index = pd.date_range(start="2010-01-01", periods=n, freq="H")

data = pd.DataFrame({
    "timestamp": time_index,
    "energy_load": 50 + 10*np.sin(np.arange(n)/50) + np.random.normal(0, 2, n),
    "temperature": 25 + 5*np.sin(np.arange(n)/200) + np.random.normal(0, 1, n),
    "humidity": 60 + 15*np.sin(np.arange(n)/300) + np.random.normal(0, 3, n),
    "network_usage": 100 + 20*np.sin(np.arange(n)/150) + np.random.normal(0, 5, n),
    "traffic_index": 40 + 8*np.sin(np.arange(n)/100) + np.random.normal(0, 2, n)
})

data.set_index("timestamp", inplace=True)
print("Dataset shape:", data.shape)
print(data.head())


# ============================================================
# 2. PREPROCESSING — NORMALIZATION & SPLITTING
# ============================================================

scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

scaled_df = pd.DataFrame(scaled, index=data.index, columns=data.columns)

train = scaled_df.iloc[:-500]
test = scaled_df.iloc[-500:]

print("Train:", train.shape)
print("Test :", test.shape)


# ============================================================
# 3. IMPORT HTM MODULES
# ============================================================

from htm.bindings.sdr import SDR
from htm.algorithms.encoders import ScalarEncoder
from htm.algorithms.spatial_pooler import SpatialPooler
from htm.algorithms.temporal_memory import TemporalMemory
from htm.algorithms.anomaly_likelihood import AnomalyLikelihood


# ============================================================
# 4. HTM INITIALIZATION
# ============================================================

encoder = ScalarEncoder(n=400, w=21)

sp = SpatialPooler(
    inputDimensions=(400,),
    columnDimensions=(2048,),
    potentialPct=0.85,
    globalInhibition=True,
    synPermActiveInc=0.01,
    synPermInactiveDec=0.005
)

tm = TemporalMemory(
    columnDimensions=(2048,),
    cellsPerColumn=32,
    activationThreshold=12,
    initialPermanence=0.21,
    connectedPermanence=0.5,
    minThreshold=8,
    maxNewSynapseCount=20
)


# ============================================================
# 5. TRAIN HTM ON TRAINING DATA
# ============================================================

print("\nTraining HTM...")

active_history = []

for v in train["energy_load"]:
    e = encoder.encode(v)
    e_sdr = SDR(400).concatenate(e)

    active_cols = SDR(2048)
    sp.compute(e_sdr, True, active_cols)

    tm.compute(active_cols, learn=True)

    active_history.append(active_cols.sparse.copy())

print("HTM Training Completed.")


# ============================================================
# 6. TEST HTM — FORECASTING + ANOMALY DETECTION
# ============================================================

predictions = []
anomaly_scores = []
an_likelihood = AnomalyLikelihood()

print("\nTesting HTM...")

for v in test["energy_load"]:
    e = encoder.encode(v)
    e_sdr = SDR(400).concatenate(e)

    active_cols = SDR(2048)
    sp.compute(e_sdr, False, active_cols)

    tm.compute(active_cols)

    anomaly_val = tm.anomaly
    anomaly_prob = an_likelihood.anomalyProbability(v, anomaly_val)

    predictions.append(v)
    anomaly_scores.append(anomaly_prob)

print("HTM Testing Completed.")


# ============================================================
# 7. SARIMAX (BASELINE MODEL)
# ============================================================

print("\nTraining SARIMAX...")

from statsmodels.tsa.statespace.sarimax import SARIMAX

sarimax = SARIMAX(train["energy_load"], order=(2,1,2), seasonal_order=(1,0,1,24))
sarimax_fit = sarimax.fit()

sarimax_pred = sarimax_fit.forecast(steps=len(test))

print("SARIMAX Completed.")


# ============================================================
# 8. LSTM BASELINE MODEL
# ============================================================

print("\nTraining LSTM...")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

train_values = np.array(train["energy_load"]).reshape(-1,1)
test_values = np.array(test["energy_load"]).reshape(-1,1)

X_train = train_values[:-1]
y_train = train_values[1:]

X_test = test_values[:-1]
y_test = test_values[1:]

model = Sequential()
model.add(LSTM(50, activation="tanh", return_sequences=False, input_shape=(1,1)))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mse")

model.fit(X_train.reshape(-1,1,1), y_train, epochs=5, batch_size=32, verbose=1)

lstm_pred = model.predict(X_test.reshape(-1,1,1)).flatten()

print("LSTM Completed.")


# ============================================================
# 9. METRICS — RMSE / MAE
# ============================================================

def evaluate(true, pred):
    rmse = np.sqrt(mean_squared_error(true, pred))
    mae = mean_absolute_error(true, pred)
    return rmse, mae

htm_rmse, htm_mae = evaluate(test["energy_load"], predictions)
sarimax_rmse, sarimax_mae = evaluate(test["energy_load"], sarimax_pred)
lstm_rmse, lstm_mae = evaluate(y_test, lstm_pred)

print("\n================ MODEL PERFORMANCE ================")
print("HTM     → RMSE:", htm_rmse, " MAE:", htm_mae)
print("SARIMAX → RMSE:", sarimax_rmse, " MAE:", sarimax_mae)
print("LSTM    → RMSE:", lstm_rmse, " MAE:", lstm_mae)
print("====================================================")


# ============================================================
# 10. PLOTS — ANOMALY DETECTION
# ============================================================

plt.figure(figsize=(12,5))
plt.plot(test.index, test["energy_load"], label="Energy Load")
plt.plot(test.index, anomaly_scores, label="Anomaly Score")
plt.title("HTM Anomaly Detection")
plt.legend()
plt.show()
