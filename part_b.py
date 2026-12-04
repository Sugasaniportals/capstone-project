"""part_b.py -- Part B: Churn Prediction You Can Trust."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_feature_table

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"

COST_FN = 1200  # missed churner
COST_FP = 300   # needless retention offer


def make_preprocessor(num_cols=None, cat_cols=None) -> ColumnTransformer:
    """Create leak-free preprocessing ColumnTransformer."""
    num_cols = NUMERIC_FEATURES if num_cols is None else num_cols
    cat_cols = CATEGORICAL_FEATURES if cat_cols is None else cat_cols
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])


def eval_threshold(y_true, probs, threshold: float) -> dict:
    """Evaluate classification metrics and business cost at a given probability threshold."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = int(COST_FN * fn + COST_FP * fp)
    return {
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "cost": cost,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))

    # ------------------------------------------------------------------
    # 1 & 2(a). Build modelling table
    # ------------------------------------------------------------------
    df = build_feature_table(subs, rech)
    recency_missing = int(df["recency_days"].isna().sum())
    churn_count = int(df["churned"].sum())
    print("=== PART B: PROBLEM FRAMING & MODELLING TABLE ===")
    print(f"Total rows: {len(df)} | Churned: {churn_count} ({churn_count / len(df) * 100:.2f}%)")
    print(f"recency_days missing count: {recency_missing}")

    # ------------------------------------------------------------------
    # 2(b). Three-way split: 60% train / 20% val / 20% test
    # ------------------------------------------------------------------
    y = df["churned"].astype(int)
    idx_all = df.index.to_numpy()
    idx_temp, idx_test = train_test_split(
        idx_all, test_size=0.2, stratify=y, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_temp, test_size=0.25, stratify=y.loc[idx_temp], random_state=42
    )

    X_train = df.loc[idx_train, ALL_FEATURES].copy()
    y_train = y.loc[idx_train].copy()
    X_val = df.loc[idx_val, ALL_FEATURES].copy()
    y_val = y.loc[idx_val].copy()
    X_test = df.loc[idx_test, ALL_FEATURES].copy()
    y_test = y.loc[idx_test].copy()
    test_ids = df.loc[idx_test, "subscriber_id"].copy()

    print("\n=== THREE-WAY SPLIT ===")
    print(f"Train: {len(X_train)} rows, {int(y_train.sum())} churners")
    print(f"Val:   {len(X_val)} rows, {int(y_val.sum())} churners")
    print(f"Test:  {len(X_test)} rows, {int(y_test.sum())} churners")

    # ------------------------------------------------------------------
    # 2(c). Leakage experiment
    # ------------------------------------------------------------------
    leaky_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leaky_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_cols = leaky_num + leaky_cat

    leaky_pipe = Pipeline([
        ("prep", make_preprocessor(leaky_num, leaky_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    leaky_pipe.fit(df.loc[idx_train, leaky_cols], y_train)
    leaky_val_pred = leaky_pipe.predict(df.loc[idx_val, leaky_cols])

    clean_rf_pipe = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    clean_rf_pipe.fit(X_train, y_train)
    clean_val_pred = clean_rf_pipe.predict(X_val)

    print("\n=== LEAKAGE EXPERIMENT (Validation Set) ===")
    print(
        f"With leakage:    accuracy={accuracy_score(y_val, leaky_val_pred):.4f}, "
        f"churn_f1={f1_score(y_val, leaky_val_pred):.4f}"
    )
    print(
        f"Without leakage: accuracy={accuracy_score(y_val, clean_val_pred):.4f}, "
        f"churn_f1={f1_score(y_val, clean_val_pred):.4f}"
    )

    # ------------------------------------------------------------------
    # 3. Preprocess without leakage
    # ------------------------------------------------------------------
    prep = make_preprocessor()
    X_train_proc = prep.fit_transform(X_train)
    X_val_proc = prep.transform(X_val)
    X_test_proc = prep.transform(X_test)

    assert not np.isnan(X_train_proc).any(), "NaNs found in transformed train"
    assert not np.isnan(X_val_proc).any(), "NaNs found in transformed val"
    assert not np.isnan(X_test_proc).any(), "NaNs found in transformed test"

    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    num_scaler = prep.named_transformers_["num"].named_steps["scaler"]
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_age_median = float(num_imputer.statistics_[age_idx])
    train_tenure_mean = float(num_scaler.mean_[tenure_idx])
    full_tenure_mean = float(df["tenure_months"].mean())

    print("\n=== PREPROCESSING STATS ===")
    print(f"Transformed output columns: {X_train_proc.shape[1]}")
    print(f"Learned median age (train): {learned_age_median:.1f}")
    print(f"Scaler mean tenure (train): {train_tenure_mean:.2f} vs full-data mean: {full_tenure_mean:.2f}")
    print("Verified zero NaNs after transform in train, val, and test.")

    # ------------------------------------------------------------------
    # 4. Baseline, simple models, and overfitting
    # ------------------------------------------------------------------
    print("\n=== BASELINE & SIMPLE MODELS (Validation Set) ===")
    majority_pred = np.zeros_like(y_val)
    print(
        f"Majority-class baseline: accuracy={accuracy_score(y_val, majority_pred):.3f}, "
        f"churn_f1={f1_score(y_val, majority_pred, zero_division=0):.3f}"
    )

    lr_base = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_val_pred = lr_base.predict(X_val)
    print(
        f"LogisticRegression(max_iter=1000): "
        f"accuracy={accuracy_score(y_val, lr_val_pred):.3f}, "
        f"precision={precision_score(y_val, lr_val_pred):.3f}, "
        f"recall={recall_score(y_val, lr_val_pred):.3f}, "
        f"f1={f1_score(y_val, lr_val_pred):.3f}"
    )

    dt_unrestricted = Pipeline([
        ("prep", make_preprocessor()),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unrestricted.fit(X_train, y_train)
    print(
        f"Unrestricted DecisionTree: train_acc={accuracy_score(y_train, dt_unrestricted.predict(X_train)):.3f}, "
        f"val_f1={f1_score(y_val, dt_unrestricted.predict(X_val)):.3f}"
    )
    print(
        f"Default RandomForest:      train_acc={accuracy_score(y_train, clean_rf_pipe.predict(X_train)):.3f}, "
        f"val_f1={f1_score(y_val, clean_val_pred):.3f}"
    )

    print("\nDecisionTree max_depth sweep (1..10):")
    for d in range(1, 11):
        dt = Pipeline([
            ("prep", make_preprocessor()),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d:2d}: train_acc={tr_acc:.3f}, val_f1={va_f1:.3f}")

    # ------------------------------------------------------------------
    # 5. Tune with 5-fold StratifiedKFold GridSearchCV (train rows only)
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("clf", LogisticRegression(max_iter=1000))]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    lr_cv_mean = float(lr_grid.cv_results_["mean_test_score"][lr_best_idx])
    lr_cv_std = float(lr_grid.cv_results_["std_test_score"][lr_best_idx])

    rf_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor()), ("clf", RandomForestClassifier(random_state=42))]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    rf_cv_mean = float(rf_grid.cv_results_["mean_test_score"][rf_best_idx])
    rf_cv_std = float(rf_grid.cv_results_["std_test_score"][rf_best_idx])

    print("\n=== GRID SEARCH CV (Train Set, 5-fold StratifiedKFold) ===")
    print(
        f"LogisticRegression (5 combos, 25 fits): best_params={lr_grid.best_params_}, "
        f"cv_f1={lr_cv_mean:.3f} (std={lr_cv_std:.3f})"
    )
    for c_val, m_val, s_val in zip(
        lr_grid.cv_results_["param_clf__C"],
        lr_grid.cv_results_["mean_test_score"],
        lr_grid.cv_results_["std_test_score"],
    ):
        print(f"    C={c_val}: mean={m_val:.4f}, std={s_val:.4f}")
    print(
        f"RandomForest (45 combos, 225 fits): best_params={rf_grid.best_params_}, "
        f"cv_f1={rf_cv_mean:.3f} (std={rf_cv_std:.3f})"
    )

    # ------------------------------------------------------------------
    # 6. Cost-optimal threshold selection on validation set, then evaluate once on test
    # ------------------------------------------------------------------
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    rf_val_probs = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]
    lr_val_probs = lr_grid.best_estimator_.predict_proba(X_val)[:, 1]

    rf_val_curve = [eval_threshold(y_val, rf_val_probs, t) for t in thresholds]
    lr_val_curve = [eval_threshold(y_val, lr_val_probs, t) for t in thresholds]

    best_rf_val = min(rf_val_curve, key=lambda r: (r["cost"], r["threshold"]))
    best_lr_val = min(lr_val_curve, key=lambda r: (r["cost"], r["threshold"]))

    print("\n=== VALIDATION COST THRESHOLD SELECTION ===")
    print(f"Best RF threshold: {best_rf_val['threshold']:.2f} -> val_cost=INR {best_rf_val['cost']:,}")
    print(f"Best LR threshold: {best_lr_val['threshold']:.2f} -> val_cost=INR {best_lr_val['cost']:,}")

    # Evaluate once on test set
    rf_test_probs = rf_grid.best_estimator_.predict_proba(X_test)[:, 1]
    lr_test_probs = lr_grid.best_estimator_.predict_proba(X_test)[:, 1]

    rf_test_res = eval_threshold(y_test, rf_test_probs, best_rf_val["threshold"])
    lr_test_res = eval_threshold(y_test, lr_test_probs, best_lr_val["threshold"])

    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (len(y_test) - y_test.sum()))

    print("\n=== TEST SET EVALUATION (Single evaluation with val-chosen thresholds) ===")
    print(f"No action cost:       INR {no_action_cost:,}")
    print(f"Offer everybody cost: INR {offer_all_cost:,}")
    for name, res in [("RandomForest", rf_test_res), ("LogisticRegression", lr_test_res)]:
        print(
            f"{name:18s} @ t={res['threshold']:.2f}: "
            f"TN={res['tn']} FP={res['fp']} FN={res['fn']} TP={res['tp']} | "
            f"P={res['precision']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} | "
            f"cost=INR {res['cost']:,} ({res['cost'] / no_action_cost * 100:.1f}% of no-action)"
        )

    # Select model using validation cost ONLY
    if best_rf_val["cost"] <= best_lr_val["cost"]:
        selected_name = "RandomForest"
        selected_model = rf_grid.best_estimator_
        selected_test_probs = rf_test_probs
        selected_test_res = rf_test_res
    else:
        selected_name = "LogisticRegression"
        selected_model = lr_grid.best_estimator_
        selected_test_probs = lr_test_probs
        selected_test_res = lr_test_res

    print(f"\nSelected model (by lowest validation cost): {selected_name}")
    assert selected_test_res["cost"] <= 0.60 * no_action_cost, "Cost bar not met"
    assert selected_test_res["recall"] >= 0.55, "Recall bar not met"
    assert selected_test_res["f1"] >= 0.50, "F1 bar not met"

    # ------------------------------------------------------------------
    # 7. Explain, persist and score
    # ------------------------------------------------------------------
    rf_est = rf_grid.best_estimator_.named_steps["clf"]
    rf_feat_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    rf_imp = (
        pd.DataFrame({"feature": rf_feat_names, "importance": rf_est.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(5)
    )
    print("\n=== MODEL INTERPRETATION ===")
    print("Top 5 RandomForest features:")
    print(rf_imp.to_string(index=False))

    lr_est = lr_grid.best_estimator_.named_steps["clf"]
    lr_feat_names = lr_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(lr_est.coef_[0], index=lr_feat_names)
    print("\nSelected LogisticRegression coefficients:")
    for fname in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "cat__auto_renew_No"]:
        if fname in lr_coefs.index:
            print(f"  {fname}: {lr_coefs[fname]:+.4f}")

    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_model, model_path)
    reloaded = joblib.load(model_path)
    reloaded_probs = reloaded.predict_proba(X_test)[:, 1]
    assert np.allclose(selected_test_probs, reloaded_probs, atol=0, rtol=0), "Reloaded predictions differ!"
    print(f"\nSaved {model_path} and verified exact prediction match after reload.")

    scores_df = pd.DataFrame({
        "subscriber_id": test_ids.values,
        "churn_probability": np.round(selected_test_probs, 6),
        "churned": y_test.values,
    })
    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    scores_df.to_csv(scores_path, index=False)
    print(f"Wrote {scores_path} ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()
