# ============================================================
# FD004 — FINAL TRAINING (LAST DANCE - FIXED)
# CNN + LSTM + TEMPORAL ATTENTION
# HEALTH-BASED TARGET + ASYMMETRIC HUBER LOSS
# ============================================================

import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Dropout, Layer
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler
import joblib

# ================= CONFIG =================

WINDOW = 30
EPOCHS = 40
BATCH = 128
LR = 5e-4

ALPHA = 0.015
MAX_RUL = 125

TRAIN_PATH = "train_FD004.txt"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fd004_final.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "fd004_scaler.save")

OP_COLS = ["altitude", "mach_number", "throttle_angle"]
DROP_SENSORS = ["sensor_1","sensor_5","sensor_10","sensor_16","sensor_18","sensor_19"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1,22) if f"sensor_{i}" not in DROP_SENSORS]
FEATURE_COLS = OP_COLS + SENSOR_COLS
N_FEATURES = len(FEATURE_COLS)

# ================= TEMPORAL ATTENTION =================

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

# ================= ASYMMETRIC HUBER LOSS =================

def asym_huber(y_true, y_pred):
    error = y_pred - y_true
    huber = tf.keras.losses.Huber()(y_true, y_pred)
    penalty = tf.where(error > 0.0, 2.0, 1.0)
    return huber * penalty

# ================= MODEL =================

def build_model():
    inp = Input(shape=(WINDOW, N_FEATURES))

    x = Conv1D(32, 3, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(inp)
    x = Conv1D(32, 3, padding="same", activation="relu", kernel_regularizer=l2(1e-4))(x)

    x = LSTM(
        64,
        return_sequences=True,
        kernel_regularizer=l2(1e-4),
        recurrent_regularizer=l2(1e-4)
    )(x)

    x = TemporalAttention()(x)
    x = Dropout(0.3)(x)

    out = Dense(1, activation="sigmoid")(x)  # health ∈ (0,1)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(learning_rate=LR, clipnorm=1.0),
        loss=asym_huber
    )
    return model

# ================= LOAD DATA =================

df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
df.columns = ["engine_id","cycle"] + OP_COLS + [f"sensor_{i}" for i in range(1,22)]
df.drop(columns=DROP_SENSORS, inplace=True)
df = df.sort_values(["engine_id","cycle"]).reset_index(drop=True)

# ================= RUL → HEALTH =================

max_cycle = df.groupby("engine_id")["cycle"].max()
df["RUL"] = max_cycle.loc[df["engine_id"]].values - df["cycle"].values
df["RUL"] = df["RUL"].clip(upper=MAX_RUL)

df["health"] = np.exp(-ALPHA * df["RUL"])

# ================= SCALE =================

scaler = StandardScaler()
df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])

# ================= WINDOWING =================

def make_windows(df):
    X, y = [], []
    for _, g in df.groupby("engine_id"):
        if len(g) < WINDOW:
            continue
        data = g[FEATURE_COLS].values
        h = g["health"].values
        for i in range(len(g) - WINDOW + 1):
            X.append(data[i:i+WINDOW])
            y.append(h[i+WINDOW-1])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

X, y = make_windows(df)
X = np.clip(X, -5, 5)

# ================= TRAIN =================

os.makedirs(MODEL_DIR, exist_ok=True)

model = build_model()
model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH,
    callbacks=[EarlyStopping(patience=6, restore_best_weights=True)],
    verbose=1
)

model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("🔥 FD004 FINAL MODEL TRAINED & SAVED (FIXED)")
