import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report

# ==============================
# 1. LOAD DATA
# ==============================
df = pd.read_csv("market_sentiment_output.csv")

import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("market_sentiment_output.csv")

print("\n==============================")
print("📂 LOADED DATA")
print("==============================")
print(df.head())


# ==============================
# 2. CLEAN + NORMALIZE STRINGS
# ==============================
sentiment_cols = [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'market_sentiment',
    'actual_next_day'
]

for col in sentiment_cols:
    df[col] = df[col].astype(str).str.strip().str.upper()


# ==============================
# 3. FIX DATE FORMAT
# ==============================
df['date'] = pd.to_datetime(df['date'], format="%Y-%m-%d")
df = df.sort_values('date').reset_index(drop=True)


# ==============================
# 4. MAP SENTIMENT → NUMBERS
# ==============================
mapping = {
    "NEGATIVE": -1,
    "NEUTRAL": 0,
    "POSITIVE": 1
}

for col in [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'actual_next_day'
]:
    df[col] = df[col].map(mapping)


# ==============================
# 5. VALIDATION CHECK (CRITICAL)
# ==============================
print("\n==============================")
print("🔍 VALIDATION AFTER MAPPING")
print("==============================")

print("Target unique:", df['actual_next_day'].unique())
print("Target dtype :", df['actual_next_day'].dtype)
print("NaNs in target:", df['actual_next_day'].isna().sum())

# Drop bad rows if any
df = df.dropna()

print("Final rows after cleaning:", len(df))


# ==============================
# 6. FEATURE ENGINEERING
# ==============================
df['shift_extreme'] = df['range_shift_sentiment'] * df['extremes_sentiment']
df['extension_extreme'] = df['range_extension_sentiment'] * df['extremes_sentiment']

df['total_score'] = (
    df['range_shift_sentiment'] +
    df['range_extension_sentiment'] +
    df['extremes_sentiment']
)


# ==============================
# 7. DEFINE FEATURES & TARGET
# ==============================
features = [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'shift_extreme',
    'extension_extreme',
    'total_score'
]

X = df[features]
y = df['actual_next_day']


# ==============================
# 8. TIME-BASED SPLIT
# ==============================
split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("\nTrain size:", len(X_train))
print("Test size :", len(X_test))


# ==============================
# 9. TRAIN MODEL
# ==============================
model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=10,
    random_state=42
)

model.fit(X_train, y_train)


# ==============================
# 10. PREDICTIONS
# ==============================
preds = model.predict(X_test)
probs = model.predict_proba(X_test)


# ==============================
# 11. EVALUATION
# ==============================
print("\n==============================")
print("📊 PERFORMANCE")
print("==============================")
print("Accuracy:", accuracy_score(y_test, preds))

print("\n==============================")
print("📊 CLASSIFICATION REPORT")
print("==============================")
print(classification_report(y_test, preds))


# ==============================
# 12. CONFUSION MATRIX
# ==============================
cm = pd.crosstab(y_test, preds, rownames=['Actual'], colnames=['Predicted'])

print("\n==============================")
print("📊 CONFUSION MATRIX")
print("==============================")
print(cm)


# ==============================
# 13. EXTRACT RULES (VERY IMPORTANT)
# ==============================
print("\n==============================")
print("🌳 LEARNED RULES")
print("==============================")
print(export_text(model, feature_names=features))


"""
# ==============================
# 14. TRADING SIGNALS (PROBABILITY BASED)
# ==============================
print("\n==============================")
print("📈 SAMPLE TRADING SIGNALS")
print("==============================")

label_map = {-1: "NEGATIVE", 0: "NEUTRAL", 1: "POSITIVE"}

for i in range(len(X_test)):
    probs_i = probs[i]
    pred_class = preds[i]
    confidence = max(probs_i)

    date = df.iloc[split + i]['date'].date()

    print(f"\nDate: {date}")
    print(f"Prediction: {label_map[pred_class]} | Confidence: {confidence:.2f}")

    # Simple trading logic
    if pred_class == 1 and confidence > 0.65:
        print("👉 Signal: BUY CE")
    elif pred_class == -1 and confidence > 0.65:
        print("👉 Signal: BUY PE")
    else:
        print("👉 Signal: NO TRADE")


# ==============================
# 15. DEBUG WRONG PREDICTIONS
# ==============================
print("\n==============================")
print("❌ WRONG PREDICTIONS")
print("==============================")

results = X_test.copy()
results['actual'] = y_test.values
results['predicted'] = preds

wrong = results[results['actual'] != results['predicted']]
print(wrong.head(20))
"""

import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==============================
# 1. LOAD DATA
# ==============================
df = pd.read_csv("market_sentiment_output.csv")

print("\n==============================")
print("📂 LOADED DATA")
print("==============================")
print(df.head())


# ==============================
# 2. CLEAN STRINGS
# ==============================
sentiment_cols = [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'market_sentiment',
    'actual_next_day'
]

for col in sentiment_cols:
    df[col] = df[col].astype(str).str.strip().str.upper()


# ==============================
# 3. FIX DATE
# ==============================
df['date'] = pd.to_datetime(df['date'], format="%Y-%m-%d")
df = df.sort_values('date').reset_index(drop=True)


# ==============================
# 4. MAP SENTIMENTS → NUMBERS
# ==============================
mapping = {
    "NEGATIVE": -1,
    "NEUTRAL": 0,
    "POSITIVE": 1
}

for col in [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'actual_next_day'
]:
    df[col] = df[col].map(mapping)


# ==============================
# 5. VALIDATION
# ==============================
print("\n==============================")
print("🔍 VALIDATION")
print("==============================")
print("Target unique:", df['actual_next_day'].unique())
print("NaNs:", df.isna().sum().sum())

# Drop any bad rows
df = df.dropna()


# ==============================
# 6. CREATE TARGET: TREND vs NO TREND
# ==============================
# 1 → trending (POSITIVE or NEGATIVE)
# 0 → sideways (NEUTRAL)
df['is_trend'] = df['actual_next_day'].apply(lambda x: 0 if x == 0 else 1)

print("\nTarget distribution:")
print(df['is_trend'].value_counts())


# ==============================
# 7. FEATURE ENGINEERING
# ==============================
df['shift_extreme'] = df['range_shift_sentiment'] * df['extremes_sentiment']
df['extension_extreme'] = df['range_extension_sentiment'] * df['extremes_sentiment']

df['total_score'] = (
    df['range_shift_sentiment'] +
    df['range_extension_sentiment'] +
    df['extremes_sentiment']
)

# Optional useful features
df['range_strength'] = (
    abs(df['range_shift_sentiment']) +
    abs(df['range_extension_sentiment'])
)

df['conflict'] = (
    df['range_shift_sentiment'] != df['range_extension_sentiment']
).astype(int)


# ==============================
# 8. DEFINE FEATURES & TARGET
# ==============================
features = [
    'range_shift_sentiment',
    'range_extension_sentiment',
    'extremes_sentiment',
    'shift_extreme',
    'extension_extreme',
    'total_score',
    'range_strength',
    'conflict'
]

X = df[features]
y = df['is_trend']


# ==============================
# 9. TIME-BASED SPLIT
# ==============================
split = int(len(df) * 0.8)

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print("\nTrain size:", len(X_train))
print("Test size :", len(X_test))


# ==============================
# 10. TRAIN MODEL
# ==============================
model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=10,
    random_state=42
)
model = DecisionTreeClassifier(
    max_depth=4,
    min_samples_leaf=10,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)


# ==============================
# 11. EVALUATION
# ==============================
preds = model.predict(X_test)

print("\n==============================")
print("📊 PERFORMANCE")
print("==============================")
print("Accuracy:", accuracy_score(y_test, preds))

print("\n==============================")
print("📊 CLASSIFICATION REPORT")
print("==============================")
print(classification_report(y_test, preds))
