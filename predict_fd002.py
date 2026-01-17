# ============================================================
# FD002 PREDICTION FILE — MATCHES TRAINING EXACTLY
# ============================================================

import os, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Layer

# ================= CONFIG =================

MODEL_PATH  = "models/fd002_best_model.keras"
XSTATS_PATH = "models/fd002_x_stats.npz"
TEST_PATH   = "test_FD002.txt"

WINDOW = 30
RUL_CAP = 130

FEATURES = [
    "altitude","mach_number","throttle_angle",
    "sensor_2","sensor_3","sensor_4","sensor_7",
    "sensor_8","sensor_9","sensor_11","sensor_12",
    "sensor_14","sensor_15","sensor_17","sensor_20","sensor_21"
]

# ================= READ ENGINE ID (FLASK SAFE) =================

eid_line = sys.stdin.readline().strip()
if not eid_line:
    print("ERROR: No engine ID provided")
    sys.exit(1)

eid = int(eid_line)

# ================= CUSTOM ATTENTION (IDENTICAL TO TRAINING) =================

@tf.keras.utils.register_keras_serializable()
class TemporalAttention(Layer):
    def build(self, s):
        self.W = self.add_weight(shape=(s[-1], s[-1]))
        self.u = self.add_weight(shape=(s[-1], 1))

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, 1))
        weights = tf.nn.softmax(tf.tensordot(score, self.u, 1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= LOAD MODEL =================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# ================= LOAD NORMALIZATION =================

stats = np.load(XSTATS_PATH)
x_mean = stats["mean"]
x_std  = stats["std"]

# ================= LOAD TEST DATA =================

df = pd.read_csv(TEST_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach_number","throttle_angle"]
    + [f"sensor_{i}" for i in range(1,22)]
)

eng = df[df.engine_id == eid].sort_values("cycle")

if eng.empty:
    print("ERROR: Invalid Engine ID")
    sys.exit(1)

# ================= WINDOWING (EXACT LOGIC) =================

if len(eng) < WINDOW:
    print("ERROR: Insufficient cycles for this engine")
    sys.exit(1)

X = eng[FEATURES].values[-WINDOW:]

# Normalize exactly like training
X = (X - x_mean) / x_std
X = np.clip(X, -5, 5)

X = X.reshape(1, WINDOW, len(FEATURES))

# ================= PREDICTION =================

log_rul = float(model.predict(X, verbose=0)[0][0])
pred_rul = np.expm1(log_rul)
pred_rul = max(0, min(RUL_CAP, pred_rul))

health = (pred_rul / RUL_CAP) * 100

# ================= OUTPUT (TEXT — FLASK FRIENDLY) =================

print("========== FD002 RESULT ==========")
print(f"Engine ID      : {eid}")
print(f"Predicted RUL  : {pred_rul:.2f}")
print(f"Health (%)     : {health:.2f}")
print("=================================")
