import numpy as np
import pandas as pd
from collections import defaultdict, Counter

import tensorflow as tf
from sklearn.model_selection import train_test_split

CSV_PATH = "data/sessions.csv"

# -------------------------
# 1. Load preprocessed YooChoose sessions
# -------------------------
print("Loading data from", CSV_PATH)
df = pd.read_csv(CSV_PATH)

required_cols = {"session_id", "item_id", "timestamp"}
if not required_cols.issubset(df.columns):
    raise ValueError(f"CSV must contain columns: {required_cols}")

print("Head of data:")
print(df.head())
print("Total rows:", len(df))

# Ensure order by session and time
df.sort_values(["session_id", "timestamp"], inplace=True)

# -------------------------
# 2. Build sequences per session
# -------------------------
sessions = defaultdict(list)

for row in df.itertuples(index=False):
    sid = row.session_id
    item = row.item_id
    ts = row.timestamp
    sessions[sid].append((ts, item))

# sort within each session and keep only item_ids
for sid in sessions:
    sessions[sid] = [it for (t, it) in sorted(sessions[sid], key=lambda x: x[0])]

print("Number of sessions before filtering:", len(sessions))

# -------------------------
# 3. Filter sessions and items
# -------------------------
MIN_SESSION_LEN = 2
MAX_SESSION_LEN = 30

# filter by session length and truncate long sessions
sessions = {
    sid: seq[:MAX_SESSION_LEN]
    for sid, seq in sessions.items()
    if len(seq) >= MIN_SESSION_LEN
}

print("Number of sessions after length filtering:", len(sessions))

# filter rare items
item_counts = Counter(it for seq in sessions.values() for it in seq)
MIN_ITEM_FREQ = 5
valid_items = {it for it, c in item_counts.items() if c >= MIN_ITEM_FREQ}

sessions = {
    sid: [it for it in seq if it in valid_items]
    for sid, seq in sessions.items()
}

# remove sessions that became too short after item filtering
sessions = {sid: seq for sid, seq in sessions.items() if len(seq) >= 2}

print("Number of sessions after item filtering:", len(sessions))

# -------------------------
# 4. Build item vocabulary (after filtering)
# -------------------------
all_items = set()
for seq in sessions.values():
    all_items.update(seq)

item2idx = {it: i + 1 for i, it in enumerate(sorted(all_items))}  # 0 = padding
idx2item = {i: it for it, i in item2idx.items()}
num_items = len(item2idx) + 1

print("Number of unique items:", num_items - 1)

# -------------------------
# 5. Create training sequences (next-item prediction)
# -------------------------
MAX_SEQ_LEN = 20

X = []
y = []

for seq in sessions.values():
    if len(seq) < 2:
        continue
    idx_seq = [item2idx[it] for it in seq]

    # sliding window: ([i1], i2), ([i1, i2], i3), ...
    for end in range(2, len(idx_seq) + 1):
        start = max(0, end - 1 - MAX_SEQ_LEN)
        input_seq = idx_seq[start:end - 1]
        target = idx_seq[end - 1]

        pad_len = MAX_SEQ_LEN - len(input_seq)
        if pad_len > 0:
            input_seq = [0] * pad_len + input_seq

        X.append(input_seq)
        y.append(target)

X = np.array(X, dtype=np.int32)
y = np.array(y, dtype=np.int32)

print("Number of training examples:", X.shape[0])
print("Example input sequence indices:", X[0] if len(X) > 0 else None)
print("Example target index:", y[0] if len(y) > 0 else None)

# -------------------------
# 6. Train / validation split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.1, random_state=42
)

print("Train size:", X_train.shape[0])
print("Val size:", X_val.shape[0])

# -------------------------
# 7. Build GRU session model (stronger)
# -------------------------
EMBED_DIM = 128
RNN_UNITS = 128

inputs = tf.keras.layers.Input(shape=(MAX_SEQ_LEN,), dtype=tf.int32)
x = tf.keras.layers.Embedding(
    input_dim=num_items,
    output_dim=EMBED_DIM,
    mask_zero=True
)(inputs)

x = tf.keras.layers.GRU(
    RNN_UNITS,
    dropout=0.2,
    recurrent_dropout=0.2,
    return_sequences=False
)(x)

outputs = tf.keras.layers.Dense(num_items, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    metrics=["sparse_categorical_accuracy"],
)

model.summary()

# -------------------------
# 8. Train with EarlyStopping + LR schedule
# -------------------------
BATCH_SIZE = 256
EPOCHS = 100  # upper bound; early stopping will cut it short

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_sparse_categorical_accuracy",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_sparse_categorical_accuracy",
        factor=0.5,
        patience=2,
        min_lr=1e-5
    )
]

history = model.fit(
    X_train,
    y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=callbacks,
)

# -------------------------
# 9. Recall@K evaluation
# -------------------------
def recall_at_k(model, X, y, k=10, batch_size=256):
    total = 0
    hit = 0
    for i in range(0, len(X), batch_size):
        xb = X[i: i + batch_size]
        yb = y[i: i + batch_size]
        preds = model.predict(xb, verbose=0)
        # k-1 because argpartition index is 0-based
        topk = np.argpartition(-preds, k - 1, axis=1)[:, :k]
        for t, tk in zip(yb, topk):
            if t in tk:
                hit += 1
            total += 1
    return hit / total if total > 0 else 0.0


rec10 = recall_at_k(model, X_val, y_val, k=10)
print(f"\nApprox Recall@10 on validation: {rec10:.4f}")

# -------------------------
# 10. Popularity baseline (optional sanity check)
# -------------------------
item_freqs = Counter(y_train)
most_popular_10 = [it for it, _ in item_freqs.most_common(10)]

def popularity_recall_at_10(y):
    hits = sum(1 for t in y if t in most_popular_10)
    return hits / len(y)

pop_rec10 = popularity_recall_at_10(y_val)
print(f"Popularity Recall@10 baseline: {pop_rec10:.4f}")

# -------------------------
# 11. Inference: recommend next items for a session
# -------------------------
def recommend_next(model, session_item_ids, top_k=5):
    """
    session_item_ids: list of raw item_id values from a session.
    """
    idx_seq = [item2idx[it] for it in session_item_ids if it in item2idx]
    if len(idx_seq) == 0:
        print("No known items in this session.")
        return []

    if len(idx_seq) > MAX_SEQ_LEN:
        idx_seq = idx_seq[-MAX_SEQ_LEN:]
    pad_len = MAX_SEQ_LEN - len(idx_seq)
    model_input = np.array([[0] * pad_len + idx_seq])

    preds = model.predict(model_input, verbose=0)[0]
    preds[0] = 0  # ignore padding
    top_indices = preds.argsort()[-top_k:][::-1]

    return [idx2item[i] for i in top_indices]


# Pick a random session and test
some_session_id = next(iter(sessions.keys()))
some_session = sessions[some_session_id][:5]
print("\nExample YooChoose session (item IDs):", some_session)

recommended = recommend_next(model, some_session, top_k=5)
print("Recommended next items:", recommended)
