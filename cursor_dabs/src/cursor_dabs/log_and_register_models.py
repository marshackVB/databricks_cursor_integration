
from typing import Iterable, Tuple
import numpy as np
import pandas as pd
import mlflow
import optuna
from mlflow.models import infer_signature
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import pyspark.sql.functions as func
from pyspark.sql.functions import col
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType,
)

from cursor_dabs.get_spark import get_spark


spark = get_spark()
mlflow.sklearn.autolog(disable=True)
mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks")



def get_spark_features():
    table_name = "shared.mlc_schema.advanced_churn_bronze_customers"
    df = spark.table(table_name)
    return df


def get_features_target() -> Tuple[pd.DataFrame, pd.Series]:
    df = get_spark_features()
    df = df.toPandas()
    df = engineer_features(df)
    y = df["churn"].map({"Yes": 1, "No": 0}).astype("int8")
    X = df.drop(columns=["churn", "customer_i_d"])
    return (X, y)

    
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features to improve model signal."""

    df = df.copy()

    numeric_cols = [
        "monthly_charges",
        "total_charges",
        "tenure",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["monthly_charges"] = df["monthly_charges"].fillna(df["monthly_charges"].median())
    missing_total_charges = df["total_charges"].isna() | (df["total_charges"] == 0)
    df["total_charges"] = df["total_charges"].fillna(df["monthly_charges"] * df["tenure"])
    df["is_total_charges_missing"] = missing_total_charges.astype("int8")

    df["lifetime_value"] = df["monthly_charges"] * df["tenure"].clip(lower=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["avg_monthly_charges"] = np.where(
            df["tenure"] > 0,
            df["total_charges"] / df["tenure"],
            df["monthly_charges"],
        )

    tenure_edges = [0, 6, 12, 24, 36, 48, 60, np.inf]
    df["tenure_bucket"] = pd.cut(
        df["tenure"].fillna(0),
        bins=tenure_edges,
        labels=[
            "0-6",
            "6-12",
            "12-24",
            "24-36",
            "36-48",
            "48-60",
            "60+",
        ],
        right=False,
    )

    service_cols = [
        "online_security",
        "online_backup",
        "device_protection",
        "tech_support",
        "streaming_t_v",
        "streaming_movies",
        "multiple_lines",
        "phone_service",
    ]
    yes_map = {
        "Yes": 1,
        "No": 0,
        "No internet service": 0,
        "No phone service": 0,
    }
    services_numeric = (
        df[service_cols]
        .replace(yes_map)
        .fillna(0)
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
    )
    df["num_services_subscribed"] = services_numeric.sum(axis=1).astype("int16")

    df["has_contract_monthly"] = (df["contract"] == "Month-to-month").astype("int8")
    df["has_long_term_contract"] = df["contract"].isin(["One year", "Two year"]).astype("int8")
    df["is_paperless"] = (df["paperless_billing"] == "Yes").astype("int8")
    df["pays_electronic_check"] = (df["payment_method"] == "Electronic check").astype("int8")
    df["senior_citizen"] = df["senior_citizen"].astype("int8")

    df["tenure"] = df["tenure"].fillna(0).astype("int16")

    return df


def create_preprocessor(
    numeric_features: Iterable[str], categorical_features: Iterable[str]
    ) -> ColumnTransformer:
    """Build a ColumnTransformer that prepares features for XGBoost."""
    numeric_transformer = Pipeline(
        steps=[
            (
                "coerce_numeric",
                FunctionTransformer(
                    lambda data: data.apply(pd.to_numeric, errors="coerce"), validate=False
                ),
            ),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, list(numeric_features)),
            ("categorical", categorical_transformer, list(categorical_features)),
        ]
    )


def train_model(
    run_name,
    experiment_name,
    disable_autolog=True,
    evaluate=True,
    n_trials: int = 25,
    early_stopping_rounds: int = 20,
    model_type: str = "xgboost",
    min_precision: float = 0.60,
):

    mlflow.set_experiment(experiment_name)
    X, y = get_features_target()

    numeric_features = [col for col in ["senior_citizen", "tenure", "monthly_charges", "total_charges"] if col in X.columns]

    categorical_features = [col for col in X.columns if col not in numeric_features]

    class_counts = y.value_counts()
    majority_count = class_counts.max()
    minority_count = class_counts.min()
    imbalance_ratio = majority_count / minority_count if minority_count else 1.0

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model_type = model_type.lower()

    def _score_with_precision_penalty(f1_value: float, precision_value: float) -> float:
        if precision_value >= min_precision:
            return f1_value
        # Penalize proportionally when precision falls below the desired minimum.
        return f1_value * max(0.0, precision_value / max(min_precision, 1e-12))

    def _train_xgboost():
        base_preprocessor = create_preprocessor(numeric_features, categorical_features)

        def train_with_params(
            xgb_params: dict[str, float | int],
        ) -> Tuple[float, float, Pipeline, float, float, float]:
            local_preprocessor = clone(base_preprocessor)
            X_train_proc = local_preprocessor.fit_transform(X_train, y_train)
            X_val_proc = local_preprocessor.transform(X_val)

            classifier = XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                use_label_encoder=False,
                random_state=42,
                tree_method="hist",
                early_stopping_rounds=early_stopping_rounds,
                **xgb_params,
            )

            classifier.fit(
                X_train_proc,
                y_train,
                eval_set=[(X_val_proc, y_val)],
                verbose=False,
            )

            val_probabilities = classifier.predict_proba(X_val_proc)[:, 1]
            auc_score = roc_auc_score(y_val, val_probabilities)

            precisions, recalls, thresholds = precision_recall_curve(y_val, val_probabilities)
            f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-12)
            usable_length = len(thresholds)
            if usable_length == 0:
                best_threshold = 0.5
                best_f1 = f1_scores[-1] if len(f1_scores) > 0 else 0.0
                best_precision = float(precisions[-1]) if len(precisions) else 0.0
                best_recall = float(recalls[-1]) if len(recalls) else 0.0
            else:
                best_index = int(np.nanargmax(f1_scores[:usable_length]))
                best_threshold = float(thresholds[best_index])
                tuned_predictions = (val_probabilities >= best_threshold).astype(int)
                best_f1 = f1_score(y_val, tuned_predictions)
                best_precision = precision_score(y_val, tuned_predictions, zero_division=0)
                best_recall = f1_scores[best_index] and (2 * precisions[best_index] * recalls[best_index] /
                                                         (precisions[best_index] + recalls[best_index] + 1e-12))
                # recompute recall for clarity
                best_recall = float(recalls[best_index])

            fitted_pipeline = Pipeline(
                steps=[
                    ("preprocessor", local_preprocessor),
                    ("model", classifier),
                ]
            )

            return best_f1, auc_score, fitted_pipeline, best_threshold, best_precision, best_recall

        def objective(trial: optuna.trial.Trial) -> float:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
                "max_depth": trial.suggest_int("max_depth", 2, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float(
                    "scale_pos_weight",
                    max(0.5, 0.5 * imbalance_ratio),
                    max(1.0, 2.5 * imbalance_ratio),
                ),
            }

            best_f1, _, _, _, best_precision, _ = train_with_params(params)
            return _score_with_precision_penalty(best_f1, best_precision)

        with mlflow.start_run(run_name=run_name) as run:

            mlflow.autolog(disable=disable_autolog)

            run_id = run.info.run_id

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

            best_params = study.best_trial.params
            mlflow.log_params({f"xgb_{key}": value for key, value in best_params.items()})
            mlflow.log_metric("best_optuna_objective", study.best_value)
            best_f1, best_auc, best_pipeline, best_threshold, best_precision, best_recall = train_with_params(best_params)
            val_probabilities = best_pipeline.predict_proba(X_val)[:, 1]
            val_predictions = (val_probabilities >= best_threshold).astype(int)
            auc = roc_auc_score(y_val, val_probabilities)
            f1 = f1_score(y_val, val_predictions)
            precision = precision_score(y_val, val_predictions, zero_division=0)
            recall = float(best_recall)

            mlflow.log_metric("val_roc_auc", auc)
            mlflow.log_metric("val_f1", f1)
            mlflow.log_metric("val_precision", precision)
            mlflow.log_metric("val_recall", recall)
            mlflow.log_metric("best_optuna_auc", best_auc)
            mlflow.log_metric("best_optuna_f1_internal", best_f1)
            mlflow.log_metric("best_optuna_precision", best_precision)
            mlflow.log_metric("decision_threshold", best_threshold)
            mlflow.log_param("decision_threshold", best_threshold)
            best_iteration = getattr(best_pipeline.named_steps["model"], "best_iteration", None)
            best_score = getattr(best_pipeline.named_steps["model"], "best_score", None)
            if best_iteration is not None:
                mlflow.log_metric("best_iteration", best_iteration)
            if best_score is not None and isinstance(best_score, (float, int)):
                mlflow.log_metric("best_iteration_auc", float(best_score))
            signature = infer_signature(X, y)

            model_info = mlflow.sklearn.log_model(
                sk_model=best_pipeline,
                signature=signature,
                input_example=X[:3],
            )

            tags = {
                "disable_autolog": disable_autolog,
                "evaluate": evaluate,
                "optuna_n_trials": n_trials,
                "optuna_direction": "maximize",
                "optuna_best_trial": study.best_trial.number,
                "optuna_objective": "val_f1",
                "model_type": "xgboost",
                "target_min_precision": min_precision,
            }

            mlflow.set_tags(tags)

            if evaluate:

                eval_dataset = X_val.copy()
                eval_dataset["label"] = y_val

                val_results = mlflow.models.evaluate(
                    model_info.model_uri,
                    data=eval_dataset,
                    targets="label",
                    model_type="classifier",
                    evaluator_config={
                        "log_explainer": True,
                        "explainer_type": "exact",
                        "log_model_explanations": True,
                        "metric_prefix": "val_",
                    },
                )

                for metric_name, value in val_results.metrics.items():
                    print(f"{metric_name}: {value}")

            model_id = getattr(model_info, "model_id", None)
            result = {
                "run_id": run_id,
                "model_id": model_id,
                "model_uri": model_info.model_uri,
                "best_params": best_params,
                "best_val_auc": auc,
                "best_val_f1": f1,
                "best_val_precision": precision,
                "best_val_recall": recall,
                "decision_threshold": best_threshold,
                "model_type": "xgboost",
            }
            return result

    def _train_catboost():
        from catboost import CatBoostClassifier

        X_cat = X.copy()
        cat_indices = [X_cat.columns.get_loc(col) for col in categorical_features]
        for col in categorical_features:
            X_cat[col] = X_cat[col].astype(str)

        X_train_cat, X_val_cat, y_train_cat, y_val_cat = train_test_split(
            X_cat, y, test_size=0.2, stratify=y, random_state=42
        )

        def train_with_params_cat(
            cb_params: dict[str, float | int],
        ) -> Tuple[float, float, CatBoostClassifier, float, float, float]:
            model = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="F1",
                random_seed=42,
                use_best_model=True,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False,
                **cb_params,
            )

            model.fit(
                X_train_cat,
                y_train_cat,
                cat_features=cat_indices,
                eval_set=(X_val_cat, y_val_cat),
                verbose=False,
            )

            val_probabilities = model.predict_proba(X_val_cat)[:, 1]
            auc_score = roc_auc_score(y_val_cat, val_probabilities)

            precisions, recalls, thresholds = precision_recall_curve(y_val_cat, val_probabilities)
            f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-12)
            usable_length = len(thresholds)
            if usable_length == 0:
                best_threshold = 0.5
                best_f1 = f1_scores[-1] if len(f1_scores) > 0 else 0.0
                best_precision = float(precisions[-1]) if len(precisions) else 0.0
                best_recall = float(recalls[-1]) if len(recalls) else 0.0
            else:
                best_index = int(np.nanargmax(f1_scores[:usable_length]))
                best_threshold = float(thresholds[best_index])
                tuned_predictions = (val_probabilities >= best_threshold).astype(int)
                best_f1 = f1_score(y_val_cat, tuned_predictions)
                best_precision = precision_score(y_val_cat, tuned_predictions, zero_division=0)
                best_recall = float(recalls[best_index])

            return best_f1, auc_score, model, best_threshold, best_precision, best_recall

        def objective(trial: optuna.trial.Trial) -> float:
            params = {
                "iterations": trial.suggest_int("iterations", 200, 1000),
                "depth": trial.suggest_int("depth", 4, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
                "border_count": trial.suggest_int("border_count", 32, 256),
                "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
                "scale_pos_weight": trial.suggest_float(
                    "scale_pos_weight",
                    max(0.5, 0.5 * imbalance_ratio),
                    max(1.0, 2.5 * imbalance_ratio),
                ),
            }

            best_f1, _, _, _, best_precision, _ = train_with_params_cat(params)
            return _score_with_precision_penalty(best_f1, best_precision)

        with mlflow.start_run(run_name=run_name) as run:

            mlflow.autolog(disable=disable_autolog)

            run_id = run.info.run_id

            study = optuna.create_study(direction="maximize")
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

            best_params = study.best_trial.params
            mlflow.log_params({f"catboost_{key}": value for key, value in best_params.items()})
            mlflow.log_metric("best_optuna_objective", study.best_value)
            best_f1, best_auc, best_model, best_threshold, best_precision, best_recall = train_with_params_cat(best_params)
            val_probabilities = best_model.predict_proba(X_val_cat)[:, 1]
            val_predictions = (val_probabilities >= best_threshold).astype(int)
            auc = roc_auc_score(y_val_cat, val_probabilities)
            f1 = f1_score(y_val_cat, val_predictions)
            precision = precision_score(y_val_cat, val_predictions, zero_division=0)
            recall = float(best_recall)

            mlflow.log_metric("val_roc_auc", auc)
            mlflow.log_metric("val_f1", f1)
            mlflow.log_metric("val_precision", precision)
            mlflow.log_metric("val_recall", recall)
            mlflow.log_metric("best_optuna_auc", best_auc)
            mlflow.log_metric("best_optuna_f1_internal", best_f1)
            mlflow.log_metric("best_optuna_precision", best_precision)
            mlflow.log_metric("decision_threshold", best_threshold)
            mlflow.log_param("decision_threshold", best_threshold)
            best_iteration = best_model.get_best_iteration()
            if best_iteration is not None:
                mlflow.log_metric("best_iteration", best_iteration)
            best_score = best_model.get_best_score()
            if best_score and "validation" in best_score and "F1" in best_score["validation"]:
                mlflow.log_metric("best_iteration_f1", best_score["validation"]["F1"])
            signature = infer_signature(X_cat, y)

            model_info = mlflow.catboost.log_model(
                cb_model=best_model,
                artifact_path="model",
                signature=signature,
                input_example=X_cat.head(3),
            )

            tags = {
                "disable_autolog": disable_autolog,
                "evaluate": evaluate,
                "optuna_n_trials": n_trials,
                "optuna_direction": "maximize",
                "optuna_best_trial": study.best_trial.number,
                "optuna_objective": "val_f1",
                "model_type": "catboost",
                "target_min_precision": min_precision,
            }

            mlflow.set_tags(tags)

            if evaluate:
                eval_dataset = X_val_cat.copy()
                eval_dataset["label"] = y_val_cat
                for col in categorical_features:
                    if col in eval_dataset.columns:
                        eval_dataset[col] = eval_dataset[col].astype(str)

                val_results = mlflow.models.evaluate(
                    model_info.model_uri,
                    data=eval_dataset,
                    targets="label",
                    model_type="classifier",
                    evaluator_config={
                        "log_explainer": True,
                        "explainer_type": "exact",
                        "log_model_explanations": True,
                        "metric_prefix": "val_",
                    },
                )

                for metric_name, value in val_results.metrics.items():
                    print(f"{metric_name}: {value}")

            model_id = getattr(model_info, "model_id", None)
            result = {
                "run_id": run_id,
                "model_id": model_id,
                "model_uri": model_info.model_uri,
                "best_params": best_params,
                "best_val_auc": auc,
                "best_val_f1": f1,
                "best_val_precision": precision,
                "best_val_recall": recall,
                "decision_threshold": best_threshold,
                "model_type": "catboost",
            }
            return result

    if model_type == "catboost":
        return _train_catboost()
    return _train_xgboost()



