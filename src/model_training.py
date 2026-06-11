
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

# LOAD DATASET
df = pd.read_csv("../data/processed/engineered_em_dataset.csv")

# FEATURES AND LABEL
features = [
    "width_um",
    "thickness_um",
    "current_ma",
    "rms_current_ma",
    "peak_current_ma",
    "temperature_c",
    "via_count",
    "metal_layer_encoded",
    "resistance_ohm",
    "area",
    "current_density",
    "current_per_via",
    "temp_current_interaction"
]

X = df[features]
y = df["em_result"]

# ENCODE THE TARGET VARIABLE:This converts ['Fail', 'Pass'] into [0, 1]
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)
# Save encoder for future inference
joblib.dump(label_encoder, "../models/label_encoder.pkl")

# TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# FEATURE SCALING (FOR NEURAL NETWORK)
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler for future inference
joblib.dump(scaler,
            "../models/scaler.pkl")

# TRAIN DECISION TREE
dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

# TRAIN RANDOM FOREST
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

rf_model.fit(X_train, y_train)

# TRAIN XGBOOST
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)

xgb_model.fit(X_train, y_train)

# TRAIN NEURAL NETWORK
nn_model = MLPClassifier(

    # Hidden layers:
    # First layer = 64 neurons
    # Second layer = 32 neurons
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=2000,
    early_stopping=True,
    random_state=42
)

nn_model.fit(
    X_train_scaled,
    y_train
)

# SAVE MODELS
joblib.dump(
    dt_model,
    "../models/decision_tree_model.pkl"
)

joblib.dump(
    rf_model,
    "../models/random_forest_model.pkl"
)

joblib.dump(
    xgb_model,
    "../models/xgboost_model.pkl"
)

joblib.dump(
    nn_model,
    "../models/neural_network_model.pkl"
)

# SAVE TEST DATA
X_test.to_csv(
    "../models/X_test.csv",
    index=False
)

pd.Series(y_test).to_csv(
    "../models/y_test.csv",
    index=False
)

print("Training complete.")
print("All models saved.")


