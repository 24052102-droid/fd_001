# =========================================================
# FD001 HIGH-QUALITY PREDICTION PIPELINE
# =========================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from tensorflow.keras.layers import Layer

# ================= CONFIG =================

MODEL_PATH  = "models/fd001_best_model.keras"
SCALER_PATH = "models/fd001_scaler.save"
DATA_PATH   = "test_FD001.txt"

WINDOW_SIZE = 50
MAX_RUL = 125
ENSEMBLE_WINDOWS = 5     # number of recent windows to average
MIN_CONF = 0.55          # minimum confidence clamp

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

# ================= CUSTOM ATTENTION =================

class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], input_shape[-1]))
        self.b = self.add_weight(shape=(input_shape[-1],))
        self.u = self.add_weight(shape=(input_shape[-1], 1))

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, 1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.u, 1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= LOAD MODEL & SCALER =================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={"TemporalAttention": TemporalAttention}
)

scaler = joblib.load(SCALER_PATH)

# ================= LOAD DATA =================

df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach","throttle"]
    + [f"sensor_{i}" for i in range(1,22)]
)

# ================= USER INPUT =================

eid = int(input("Enter Engine ID: "))
eng = df[df.engine_id == eid].sort_values("cycle")

if eng.empty:
    print("❌ Invalid Engine ID")
    exit()

X_raw = eng[SENSOR_COLS].values

# ================= BUILD ENSEMBLE WINDOWS =================

def build_window(X, start):
    window = X[start:start+WINDOW_SIZE]
    if len(window) < WINDOW_SIZE:
        pad = np.repeat(window[0:1], WINDOW_SIZE - len(window), axis=0)
        window = np.vstack([pad, window])
    return window

windows = []
start_idx = max(0, len(X_raw) - WINDOW_SIZE - ENSEMBLE_WINDOWS + 1)

for i in range(start_idx, len(X_raw) - WINDOW_SIZE + 1):
    windows.append(build_window(X_raw, i))

# fallback (short engines)
if not windows:
    windows = [build_window(X_raw, 0)]

# ================= PREDICT =================

preds = []
for w in windows:
    w = scaler.transform(w)
    w = np.clip(w, -5, 5)
    w = w.reshape(1, WINDOW_SIZE, len(SENSOR_COLS))
    preds.append(float(model.predict(w, verbose=0)[0][0]))

preds = np.array(preds)
mean_rul = preds.mean()
std_rul = preds.std()

# ================= STABILIZATION =================

cycles = len(X_raw)
early_factor = min(1.0, cycles / 100)
mean_rul *= early_factor + (1 - early_factor) * 0.85

mean_rul = max(0, min(MAX_RUL, mean_rul))

# confidence score
conf = max(MIN_CONF, 1 - (std_rul / MAX_RUL))

health = (mean_rul / MAX_RUL) * 100

# ================= OUTPUT =================

print("\n========== FD001 SMART PREDICTION ==========")
print(f"Engine ID          : {eid}")
print(f"Cycles Observed    : {cycles}")
print(f"Predicted RUL      : {mean_rul:.2f}")
print(f"Health (%)         : {health:.2f}")
print(f"Confidence Score   : {conf*100:.1f}%")
print("===========================================\n")
