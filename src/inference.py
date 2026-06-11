
import pandas as pd
import joblib

# LOAD TRAINED MODEL
model = joblib.load(
    "../models/xgboost_model.pkl"
)

# LOAD LABEL ENCODER
label_encoder = joblib.load(
    "../models/label_encoder.pkl"
)

# LOAD INPUT CSV
input_file = (
    "../data/inference/new_em_samples.csv"
)

df = pd.read_csv(input_file)

print("\nInput Samples:")
print(df.head())

# FEATURE ENGINEERING: MUST MATCH TRAINING PIPELINE
# Area
df["area"] = (
    df["width_um"] *
    df["thickness_um"]
)

# Current Density
df["current_density"] = (
    df["current_ma"] /
    df["area"]
)

# Current Per Via
df["current_per_via"] = (
    df["current_ma"] /
    (df["via_count"] + 1)
)

# Temperature × Current
df["temp_current_interaction"] = (
    df["temperature_c"] *
    df["current_ma"]
)

# FEATURE ORDER: MUST MATCH TRAINING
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

X_input = df[features]

# PREDICTIONS
predictions = model.predict(X_input)

# PREDICTION PROBABILITIES
prediction_probabilities = (
    model.predict_proba(X_input)
)

# CONVERT LABELS BACK
prediction_labels = (
    label_encoder.inverse_transform(
        predictions
    )
)

# ADD RESULTS TO DATAFRAME
df["prediction"] = prediction_labels

df["fail_probability"] = (
    prediction_probabilities[:, 0]
)

df["pass_probability"] = (
    prediction_probabilities[:, 1]
)

# SAVE OUTPUT CSV
output_file = (
    "../data/inference/em_predictions.csv"
)

df.to_csv(
    output_file,
    index=False
)

print("\n")
print("=" * 50)
print("INFERENCE COMPLETE")
print("=" * 50)

print(f"\nResults saved to:\n{output_file}")

print("\nPrediction Summary:")
print(
    df[
        [
            "prediction",
            "fail_probability",
            "pass_probability"
        ]
    ].head()
)


