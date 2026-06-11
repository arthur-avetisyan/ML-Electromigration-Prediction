
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt
import seaborn as sns

# LOAD TEST DATA
X_test = pd.read_csv(
    "../models/X_test.csv"
)

y_test = pd.read_csv(
    "../models/y_test.csv"
).squeeze()

# LOAD SCALER (Needed for Neural Network)
scaler = joblib.load(
    "../models/scaler.pkl"
)

X_test_scaled = scaler.transform(X_test)

# LOAD LABEL ENCODER
label_encoder = joblib.load(
    "../models/label_encoder.pkl"
)

# FEATURE LIST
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

# LOAD TRAINED MODELS
dt_model = joblib.load(
    "../models/decision_tree_model.pkl"
)

rf_model = joblib.load(
    "../models/random_forest_model.pkl"
)

xgb_model = joblib.load(
    "../models/xgboost_model.pkl"
)

nn_model = joblib.load(
    "../models/neural_network_model.pkl"
)

# EVALUATION FUNCTION
def evaluate_model(model,
                   name,
                   X_input):

    print("\n")
    print("=" * 50)
    print(f"MODEL: {name}")
    print("=" * 50)

    # PREDICTIONS
    y_pred = model.predict(X_input)

    # ACCURACY
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    print(f"\nAccuracy: {accuracy:.4f}")

    # CLASSIFICATION REPORT
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_
        )
    )

    # CONFUSION MATRIX
    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print("\nConfusion Matrix:")
    print(cm)

    # PLOT CONFUSION MATRIX
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=label_encoder.classes_
    )

    disp.plot(cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.show()

# FEATURE IMPORTANCE FUNCTION
def plot_feature_importance(model,
                            name):

    # Neural networks do not have feature_importances_

    if not hasattr(model,
                   "feature_importances_"):

        print(f"\n{name} does not support "
              f"direct feature importance.")

        return

    importance = model.feature_importances_
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance
    })

    # Sort descending
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n")
    print("=" * 50)
    print(f"{name} FEATURE IMPORTANCE")
    print("=" * 50)
    print(importance_df)

    # PLOT
    plt.figure(figsize=(8, 6))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df
    )

    plt.title(f"{name} Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.show()

# RUN EVALUATION
evaluate_model(
    dt_model,
    "Decision Tree",
    X_test
)

evaluate_model(
    rf_model,
    "Random Forest",
    X_test
)

evaluate_model(
    xgb_model,
    "XGBoost",
    X_test
)

evaluate_model(
    nn_model,
    "Neural Network",
    X_test_scaled
)

# FEATURE IMPORTANCE ANALYSIS
plot_feature_importance(
    dt_model,
    "Decision Tree"
)

plot_feature_importance(
    rf_model,
    "Random Forest"
)

plot_feature_importance(
    xgb_model,
    "XGBoost"
)

plot_feature_importance(
    nn_model,
    "Neural Network"
)

print("\nEvaluation complete.")

