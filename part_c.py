"""part_c.py -- Part C: Segments, Spend Model and Revenue at Risk."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
COLLINEAR_COLS = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]
SPEND_FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

    # ------------------------------------------------------------------
    # 1. K-Means Clustering (K = 2..8)
    # ------------------------------------------------------------------
    X_clust = subs[CLUSTER_COLS].to_numpy(dtype=float)
    clust_scaler = StandardScaler()
    X_clust_scaled = clust_scaler.fit_transform(X_clust)

    print("=== PART C: K-MEANS ELBOW & SILHOUETTE ===")
    km_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_clust_scaled)
        sil = silhouette_score(X_clust_scaled, labels)
        km_models[k] = km
        print(f"K={k}: inertia={km.inertia_:.1f}, silhouette={sil:.3f}")

    # ------------------------------------------------------------------
    # 2. Profile, Name and Assign (Chosen K = 4)
    # ------------------------------------------------------------------
    chosen_k = 4
    km4 = km_models[chosen_k]
    subs["segment_id"] = km4.labels_

    profile = (
        subs.groupby("segment_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_monthly_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )

    premium_id = int(profile.loc[profile["mean_monthly_inr"].idxmax(), "segment_id"])
    at_risk_id = int(profile.loc[profile["churn_rate"].idxmax(), "segment_id"])

    # Assign descriptive business names to the remaining two clusters
    seg_names = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
    }
    remaining = profile[~profile["segment_id"].isin(seg_names.keys())].sort_values(
        "mean_monthly_inr", ascending=False
    )
    remaining_labels = ["Steady Core", "Budget Casual"]
    for (_, row), label in zip(remaining.iterrows(), remaining_labels):
        seg_names[int(row["segment_id"])] = label

    profile["segment_name"] = profile["segment_id"].map(seg_names)
    subs["segment_name"] = subs["segment_id"].map(seg_names)

    print(f"\n=== SEGMENT PROFILES (K={chosen_k}) ===")
    print(profile.to_string(index=False))

    # Hand assignment for new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_raw = np.array([4.0, 15.0, 520.0])
    new_scaled = (new_raw - clust_scaler.mean_) / clust_scaler.scale_
    dists = np.linalg.norm(km4.cluster_centers_ - new_scaled, axis=1)
    hand_cid = int(np.argmin(dists))
    pred_cid = int(km4.predict(new_scaled.reshape(1, -1))[0])
    assert hand_cid == pred_cid, f"Hand assignment ({hand_cid}) != predict ({pred_cid})"

    print("\n=== NEW SUBSCRIBER HAND ASSIGNMENT ===")
    print(f"Raw: {new_raw.tolist()}")
    print(f"Scaled: {np.round(new_scaled, 4).tolist()}")
    for cid in range(chosen_k):
        print(f"  Cluster {cid} ({seg_names[cid]}): distance={dists[cid]:.4f}")
    print(f"Nearest centroid: Cluster {hand_cid} ({seg_names[hand_cid]}), kmeans.predict={pred_cid}")

    seg_path = os.path.join(OUT_DIR, "segments.csv")
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(seg_path, index=False)
    print(f"Wrote {seg_path} ({len(subs)} rows).")

    # ------------------------------------------------------------------
    # 3. Collinearity & Spend Model (Ridge / Lasso)
    # ------------------------------------------------------------------
    corr = subs[COLLINEAR_COLS].corr()
    print("\n=== VIEWING FEATURE CORRELATION MATRIX ===")
    print(corr.round(3).to_string())
    print("Pairs with |r| > 0.9:")
    for i, c1 in enumerate(COLLINEAR_COLS):
        for c2 in COLLINEAR_COLS[i + 1 :]:
            val = corr.loc[c1, c2]
            if abs(val) > 0.9:
                print(f"  {c1} -- {c2}: {val:.3f}")

    active = subs[subs["churned"] == 0].copy()
    X_sp = active[SPEND_FEATURES]
    y_sp = active["next_cycle_recharge_inr"].astype(float)

    X_sp_train, X_sp_test, y_sp_train, y_sp_test = train_test_split(
        X_sp, y_sp, test_size=0.2, random_state=42
    )
    print(f"\n=== SPEND MODEL SPLIT (churned == 0) ===")
    print(f"Train: {len(X_sp_train)} rows, Test: {len(X_sp_test)} rows")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    ols_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    ols_pipe.fit(X_sp_train, y_sp_train)

    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_sp_train, y_sp_train)

    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_sp_train, y_sp_train)

    print("\n=== SPEND MODEL PERFORMANCE ===")
    for name, model, best_alpha, cv_r2 in [
        ("LinearRegression", ols_pipe, "N/A", None),
        ("Ridge", ridge_grid.best_estimator_, ridge_grid.best_params_["reg__alpha"], ridge_grid.best_score_),
        ("Lasso", lasso_grid.best_estimator_, lasso_grid.best_params_["reg__alpha"], lasso_grid.best_score_),
    ]:
        preds = model.predict(X_sp_test)
        r2 = r2_score(y_sp_test, preds)
        mae = mean_absolute_error(y_sp_test, preds)
        rmse = root_mean_squared_error(y_sp_test, preds)
        cv_str = f"{cv_r2:.5f}" if cv_r2 is not None else "N/A"
        print(f"  {name:16s} | best_alpha={str(best_alpha):5s} | CV_R2={cv_str:7s} | test_R2={r2:.5f} | MAE={mae:.2f} | RMSE={rmse:.2f}")

    lasso_coefs = pd.Series(
        lasso_grid.best_estimator_.named_steps["reg"].coef_, index=SPEND_FEATURES
    )
    print("\nLasso coefficients (standardized features):")
    print(lasso_coefs.round(4).to_string())
    zero_coefs = lasso_coefs[lasso_coefs == 0].index.tolist()
    print(f"Zeroed features: {zero_coefs}")

    # Stability experiment across five 80% subsamples
    hrs_idx = SPEND_FEATURES.index("hours_watched_per_week")
    ols_coefs, ridge30_coefs = [], []
    for k in range(5):
        X_sub = X_sp_train.sample(frac=0.8, random_state=k)
        y_sub = y_sp_train.loc[X_sub.index]
        p_ols = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(X_sub, y_sub)
        p_r30 = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(X_sub, y_sub)
        ols_coefs.append(float(p_ols.named_steps["reg"].coef_[hrs_idx]))
        ridge30_coefs.append(float(p_r30.named_steps["reg"].coef_[hrs_idx]))

    print("\n=== STABILITY EXPERIMENT (hours_watched_per_week coeff across 5 x 80% subsamples) ===")
    print(f"OLS coeffs:       {[round(c, 4) for c in ols_coefs]}")
    print(f"Ridge(30) coeffs: {[round(c, 4) for c in ridge30_coefs]}")
    print(f"OLS std (ddof=0):       {np.std(ols_coefs, ddof=0):.4f} (ddof=1: {np.std(ols_coefs, ddof=1):.4f})")
    print(f"Ridge(30) std (ddof=0): {np.std(ridge30_coefs, ddof=0):.4f} (ddof=1: {np.std(ridge30_coefs, ddof=1):.4f})")

    # ------------------------------------------------------------------
    # 4. Revenue at Risk on Part B's 480 Test Subscribers
    # ------------------------------------------------------------------
    test_merged = (
        test_scores
        .merge(subs[["subscriber_id", "segment_name"] + SPEND_FEATURES], on="subscriber_id", how="left")
    )
    best_ridge = ridge_grid.best_estimator_
    test_merged["predicted_next_recharge_inr"] = np.round(
        best_ridge.predict(test_merged[SPEND_FEATURES]), 2
    )
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2
    )

    priority = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)
        .loc[:, [
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]]
        .copy()
    )

    prio_path = os.path.join(OUT_DIR, "retention_priority.csv")
    priority.to_csv(prio_path, index=False)

    total_rar = float(priority["revenue_at_risk_inr"].sum())
    actual_churned = int(priority["churned"].sum())
    print("\n=== TOP 15 REVENUE AT RISK (Test Set) ===")
    print(priority.to_string(index=False))
    print(f"\nTotal revenue at risk (top 15): INR {total_rar:,.2f}")
    print(f"Actual churners among top 15:   {actual_churned} of 15")
    assert actual_churned >= 9, f"Expected >= 9 churners in top 15, got {actual_churned}"


if __name__ == "__main__":
    main()
