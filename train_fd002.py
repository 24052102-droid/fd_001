# ============================================================
# FD002 TRAINING FILE — CNN + LSTM + SERIALIZABLE ATTENTION
# ============================================================

import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

# ================= CONFIG =================

TRAIN_PATH = "train_FD002.txt"
MODEL_DIR = "models"

MODEL_PATH = os.path.join(MODEL_DIR, "fd002_best_model.keras")
XSTATS_PATH = os.path.join(MODEL_DIR, "fd002_x_stats.npz")

WINDOW = 30
RUL_CAP = 130
EPOCHS = 45
BATCH = 128

FEATURES = [
    "altitude","mach_number","throttle_angle",
    "sensor_2","sensor_3","sensor_4","sensor_7",
    "sensor_8","sensor_9","sensor_11","sensor_12",
    "sensor_14","sensor_15","sensor_17","sensor_20","sensor_21"
]

# ================= LOAD DATA =================

df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach_number","throttle_angle"]
    + [f"sensor_{i}" for i in range(1,22)]
)

df["RUL"] = df.groupby("engine_id")["cycle"].transform("max") - df["cycle"]

# ================= WINDOWING =================

def make_windows(df):
    X, y = [], []
    for _, g in df.groupby("engine_id"):
        data = g[FEATURES].values
        rul = np.minimum(g["RUL"].values, RUL_CAP)
        for i in range(len(g) - WINDOW + 1):
            X.append(data[i:i+WINDOW])
            y.append(np.log1p(rul[i+WINDOW-1]))
    return np.array(X), np.array(y)

X, y = make_windows(df)

# ================= NORMALIZE =================

x_mean = X.mean(axis=(0,1))
x_std  = X.std(axis=(0,1)) + 1e-6

X = (X - x_mean) / x_std
X = np.clip(X, -5, 5)

# ================= ENGINE SPLIT =================

engines = df.engine_id.unique()
train_ids = engines[:200]

tr, va = [], []
idx = 0

for eid, g in df.groupby("engine_id"):
    n = len(g) - WINDOW + 1
    ids = list(range(idx, idx+n))
    (tr if eid in train_ids else va).extend(ids)
    idx += n

X_tr, X_va = X[tr], X[va]
y_tr, y_va = y[tr], y[va]

# ============================================================
# 🔥 SERIALIZABLE TEMPORAL ATTENTION (FIXED)
# ============================================================

@tf.keras.utils.register_keras_serializable()
class TemporalAttention(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="W",
            shape=(input_shape[-1], input_shape[-1]),
            initializer="glorot_uniform"
        )
        self.u = self.add_weight(
            name="u",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform"
        )
        super().build(input_shape)

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, axes=1))
        weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

    def get_config(self):
        return super().get_config()

# ================= MODEL =================

def build_model():
    inp = Input(shape=(WINDOW, len(FEATURES)))
    x = Conv1D(128, 3, padding="same", activation="relu")(inp)
    x = Conv1D(128, 3, padding="same", activation="relu")(x)
    x = LSTM(128, return_sequences=True)(x)
    x = TemporalAttention()(x)
    x = Dropout(0.4)(x)
    out = Dense(1)(x)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(2e-4),
        loss=tf.keras.losses.Huber(delta=20)
    )
    return model

# ================= TRAIN =================

os.makedirs(MODEL_DIR, exist_ok=True)

K.clear_session()
model = build_model()

model.fit(
    X_tr, y_tr,
    epochs=EPOCHS,
    batch_size=BATCH,
    validation_data=(X_va, y_va),
    verbose=1
)

# ================= SAVE =================

model.save(MODEL_PATH)
np.savez(XSTATS_PATH, mean=x_mean, std=x_std)

print("✅ FD002 MODEL + NORMALIZATION STATS SAVED (SERIALIZATION SAFE)")
