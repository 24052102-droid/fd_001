# ============================================================
# FD004 — FINAL PREDICTION SCRIPT (BUG-FREE)
# ============================================================

import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib

from tensorflow.keras.layers import Layer

# ================= CONFIG =================

WINDOW = 30
ALPHA = 0.015
MAX_RUL = 125

MODEL_PATH = "models/fd004_final.keras"
SCALER_PATH = "models/fd004_scaler.save"
TEST_PATH = "test_FD004.txt"

OP_COLS = ["altitude", "mach_number", "throttle_angle"]
DROP_SENSORS = ["sensor_1","sensor_5","sensor_10","sensor_16","sensor_18","sensor_19"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1,22) if f"sensor_{i}" not in DROP_SENSORS]
FEATURE_COLS = OP_COLS + SENSOR_COLS

# ================= CUSTOM ATTENTION =================

@tf.keras.utils.register_keras_serializable()
class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], input_shape[-1]),
            initializer="glorot_uniform",
            trainable=True
        )
        self.u = self.add_weight(
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )

    def call(self, x):
        score = tf.tanh(tf.matmul(x, self.W))
        weights = tf.nn.softmax(tf.matmul(score, self.u), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= CUSTOM LOSS =================

@tf.keras.utils.register_keras_serializable()
def asym_huber(y_true, y_pred):
    error = y_pred - y_true
    huber = tf.keras.losses.Huber()(y_true, y_pred)
    penalty = tf.where(error > 0.0, 2.0, 1.0)
    return huber * penalty

# ================= LOAD MODEL & SCALER =================

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "TemporalAttention": TemporalAttention,
        "asym_huber": asym_huber
    }
)

scaler = joblib.load(SCALER_PATH)

# ================= LOAD TEST DATA =================

df = pd.read_csv(TEST_PATH, sep=r"\s+", header=None)
df.columns = ["engine_id","cycle"] + OP_COLS + [f"sensor_{i}" for i in range(1,22)]
df.drop(columns=DROP_SENSORS, inplace=True)
df = df.sort_values(["engine_id","cycle"]).reset_index(drop=True)

# ================= PREDICTION FUNCTION =================

def predict_engine(engine_id: int):
    g = df[df["engine_id"] == engine_id]

    if len(g) < WINDOW:
        raise ValueError("Engine length < WINDOW")

    # ✅ TAKE LAST WINDOW (CRITICAL)
    x = g[FEATURE_COLS].values[-WINDOW:]
    x = scaler.transform(x)
    x = np.clip(x, -5, 5)
    x = x[np.newaxis, ...]

    # Predict health
    health = model.predict(x, verbose=0)[0, 0]

    # Convert health → RUL
    pred_rul = -np.log(health + 1e-6) / ALPHA
    pred_rul = np.clip(pred_rul, 0, MAX_RUL)

    return pred_rul, health * 100

# ================= CLI =================

if __name__ == "__main__":
    engine_id = int(input("Enter Engine ID: "))

    rul, health = predict_engine(engine_id)

    print("\n========== FD004 FINAL RESULT ==========")
    print("Engine ID      :", engine_id)
    print("Predicted RUL  :", round(rul, 2))
    print("Health (%)     :", round(health, 2))
    print("=======================================\n")
