import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix

FEATURES = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
]
TARGET = "Engine Condition"

def main():
    data_dir = Path("workflow_data")
    deployment_dir = Path("deployment")
    artifacts_dir = Path("artifacts")
    deployment_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze("columns")

    X_train = X_train[FEATURES]
    X_test = X_test[FEATURES]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    experiments = [
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
            {
                "max_depth": [5, 10, None],
                "min_samples_split": [2, 5]
            }
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [100],
                "max_depth": [10, None],
                "min_samples_split": [2, 5]
            }
        ),
        (
            "AdaBoost",
            AdaBoostClassifier(random_state=42),
            {
                "n_estimators": [50, 100],
                "learning_rate": [0.5, 1.0]
            }
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=42),
            {
                "n_estimators": [100],
                "learning_rate": [0.05, 0.1],
                "max_depth": [2, 3]
            }
        ),
    ]

    rows = []
    fitted_models = {}

    for name, estimator, param_grid in experiments:
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=-1,
            refit=True
        )
        search.fit(X_train, y_train)

        best = search.best_estimator_
        y_pred = best.predict(X_test)
        y_prob = best.predict_proba(X_test)[:, 1]

        rows.append({
            "Model": name,
            "Best CV Weighted F1": search.best_score_,
            "Best Parameters": json.dumps(search.best_params_, default=str),
            "Test Accuracy": accuracy_score(y_test, y_pred),
            "Test Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Test Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "Test Weighted F1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "ROC AUC": roc_auc_score(y_test, y_prob),
            "PR AUC": average_precision_score(y_test, y_prob)
        })
        fitted_models[name] = (search.best_score_, best, search.best_params_)

    results = pd.DataFrame(rows).sort_values(
        "Best CV Weighted F1", ascending=False
    ).reset_index(drop=True)

    best_name = results.loc[0, "Model"]
    best_cv, best_model, best_params = fitted_models[best_name]

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "maintenance_precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "maintenance_recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    joblib.dump(best_model, deployment_dir / "engine_condition_model.pkl")

    metadata = {
        "project": "Engine Failure Prediction",
        "model_name": best_name,
        "model_file": "engine_condition_model.pkl",
        "target_column": TARGET,
        "target_mapping": {"0": "Normal Operation", "1": "Requires Maintenance"},
        "features": FEATURES,
        "classification_threshold": 0.50,
        "selection_metric": "3-fold Stratified Cross-Validated Weighted F1",
        "cross_validated_weighted_f1": float(best_cv),
        "best_parameters": best_params,
        "test_metrics": metrics
    }

    with open(deployment_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    results.to_csv(artifacts_dir / "github_actions_experiment_log.csv", index=False)
    pd.DataFrame([{
        "Selected Model": best_name,
        "Best CV Weighted F1": best_cv,
        "Best Parameters": json.dumps(best_params, default=str),
        **metrics
    }]).to_csv(artifacts_dir / "github_actions_best_model_summary.csv", index=False)

    print("GitHub Actions model training completed.")
    print(results.to_string(index=False))
    print(f"\nSelected model: {best_name}")
    print(f"Best CV weighted F1: {best_cv:.4f}")

if __name__ == "__main__":
    main()