"""
AXIOM — Auto ML Engine
Automatically detects problem type and runs best algorithms
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────
# PROBLEM TYPE DETECTION
# ─────────────────────────────────────────────────────────────────

def detect_problem(df, target_col):
    """Automatically detect problem type from target column"""
    y = df[target_col].dropna()
    n_unique = y.nunique()
    dtype = str(y.dtype)

    if "int" in dtype or "float" in dtype:
        if n_unique == 2:
            return "binary_classification"
        elif n_unique <= 15:
            return "multiclass_classification"
        else:
            return "regression"
    else:
        if n_unique == 2:
            return "binary_classification"
        elif n_unique <= 20:
            return "multiclass_classification"
        else:
            return "regression"


def auto_detect_target(df):
    """Heuristic: detect the most likely target column"""
    candidates = []
    bool_like = [c for c in df.columns if df[c].nunique() == 2 and
                 any(k in c.lower() for k in ["churn","attrition","défaut","default","fraud",
                                               "retour","return","risque","target","label",
                                               "classe","class","outcome","result","default"])]
    if bool_like:
        return bool_like[0], "binary_classification"

    int_binary = [c for c in df.columns if df[c].dtype in ["int64","int32"] and
                  df[c].nunique() == 2 and df[c].min() == 0 and df[c].max() == 1]
    if int_binary:
        return int_binary[0], "binary_classification"

    low_cardinality = [c for c in df.columns if df[c].dtype == "object" and
                       2 < df[c].nunique() <= 15]
    if low_cardinality:
        return low_cardinality[0], "multiclass_classification"

    numeric_targets = [c for c in df.columns if df[c].dtype in ["float64","float32"]
                       and df[c].nunique() > 20]
    if numeric_targets:
        return numeric_targets[0], "regression"

    return df.columns[-1], detect_problem(df, df.columns[-1])


def auto_prepare_features(df, target_col):
    """Auto feature engineering: encode, scale, handle missing"""
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.impute import SimpleImputer

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    # Drop ID-like and date columns
    drop_cols = []
    for c in X.columns:
        if X[c].dtype == "object" and X[c].nunique() > 50:
            drop_cols.append(c)
        if "date" in c.lower() or "id" in c.lower() or "index" in c.lower():
            drop_cols.append(c)
    X = X.drop(columns=list(set(drop_cols)), errors="ignore")

    # Encode categoricals
    cat_cols = X.select_dtypes(include="object").columns.tolist()
    le_map = {}
    for c in cat_cols:
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c].astype(str))
        le_map[c] = le

    # Encode datetime
    for c in X.select_dtypes(include="datetime").columns:
        X[f"{c}_year"]  = X[c].dt.year
        X[f"{c}_month"] = X[c].dt.month
        X[f"{c}_dow"]   = X[c].dt.dayofweek
        X = X.drop(columns=[c])

    # Encode target
    le_target = None
    if y.dtype == "object":
        le_target = LabelEncoder()
        y = pd.Series(le_target.fit_transform(y.astype(str)), index=y.index)
    elif str(y.dtype) == "bool":
        y = y.astype(int)

    # Impute
    imputer = SimpleImputer(strategy="median")
    X_arr = imputer.fit_transform(X)
    X = pd.DataFrame(X_arr, columns=X.columns, index=X.index[:len(X_arr)])

    return X, y, cat_cols, le_map, le_target


# ─────────────────────────────────────────────────────────────────
# TRAINING ENGINE
# ─────────────────────────────────────────────────────────────────

def train_classification(X, y, problem_type):
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                                   ExtraTreesClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                                  classification_report, confusion_matrix)
    from sklearn.preprocessing import StandardScaler
    import time

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sc, y, test_size=0.2, random_state=42,
        stratify=y if problem_type == "binary_classification" else None
    )

    models = {
        "Random Forest":          RandomForestClassifier(n_estimators=150, max_depth=None, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42),
        "Extra Trees":            ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Régression Logistique":  LogisticRegression(max_iter=1000, random_state=42, C=1.0),
        "KNN":                    KNeighborsClassifier(n_neighbors=7, metric="minkowski"),
    }

    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, mdl in models.items():
        t0 = time.time()
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        elapsed = round(time.time() - t0, 2)

        acc = accuracy_score(y_te, y_pred)
        f1  = f1_score(y_te, y_pred, average="weighted")
        cv_scores = cross_val_score(mdl, X_sc, y, cv=cv, scoring="f1_weighted", n_jobs=-1)

        auc = None
        if problem_type == "binary_classification" and hasattr(mdl, "predict_proba"):
            proba = mdl.predict_proba(X_te)[:, 1]
            try:
                auc = roc_auc_score(y_te, proba)
            except: pass

        results[name] = {
            "model": mdl,
            "accuracy": acc,
            "f1": f1,
            "auc": auc,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_test": y_te.values,
            "time": elapsed,
            "cm": confusion_matrix(y_te, y_pred).tolist(),
            "report": classification_report(y_te, y_pred, output_dict=True),
            "importances": getattr(mdl, "feature_importances_", None),
        }
        if auc is None and hasattr(mdl, "predict_proba"):
            results[name]["proba"] = mdl.predict_proba(X_te)[:, 1]
        elif auc is not None:
            results[name]["proba"] = mdl.predict_proba(X_te)[:, 1]

    # Best model
    best = max(results, key=lambda k: results[k]["cv_mean"])
    return results, best, X_te, y_te, scaler


def train_regression(X, y):
    from sklearn.model_selection import train_test_split, cross_val_score, KFold
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
    from sklearn.linear_model import Ridge, Lasso, ElasticNet
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler
    import time

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.2, random_state=42)

    models = {
        "Random Forest":       RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, random_state=42),
        "Extra Trees":         ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=-1),
        "Ridge":               Ridge(alpha=1.0),
        "ElasticNet":          ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=2000),
        "KNN":                 KNeighborsRegressor(n_neighbors=7),
    }

    results = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, mdl in models.items():
        t0 = time.time()
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        elapsed = round(time.time() - t0, 2)

        mae  = mean_absolute_error(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2   = r2_score(y_te, y_pred)
        mape = np.mean(np.abs((y_te - y_pred) / (np.abs(y_te) + 1e-9))) * 100
        cv_scores = cross_val_score(mdl, X_sc, y, cv=cv, scoring="r2", n_jobs=-1)

        results[name] = {
            "model": mdl,
            "mae": mae, "rmse": rmse, "r2": r2, "mape": mape,
            "cv_mean": cv_scores.mean(),
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_test": y_te.values,
            "time": elapsed,
            "importances": getattr(mdl, "feature_importances_", None),
        }

    best = max(results, key=lambda k: results[k]["r2"])
    return results, best, X_te, y_te, scaler


def run_clustering(X):
    from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    from sklearn.decomposition import PCA
    import time

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X.select_dtypes(include=np.number).dropna())

    # Auto K selection via silhouette
    best_k, best_sil = 3, -1
    for k in range(2, min(9, len(X_sc) // 10 + 2)):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_sc)
        sil = silhouette_score(X_sc, lbl)
        if sil > best_sil:
            best_sil, best_k = sil, k

    models = {
        f"K-Means (k={best_k})": KMeans(n_clusters=best_k, random_state=42, n_init=10),
        "Gaussian Mixture":      GaussianMixture(n_components=best_k, random_state=42),
        "Agglomerative":         AgglomerativeClustering(n_clusters=best_k),
    }

    results = {}
    for name, mdl in models.items():
        t0 = time.time()
        if hasattr(mdl, "fit_predict"):
            labels = mdl.fit_predict(X_sc)
        else:
            mdl.fit(X_sc)
            labels = mdl.predict(X_sc)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        sil = silhouette_score(X_sc, labels) if n_clusters > 1 else 0
        db  = davies_bouldin_score(X_sc, labels) if n_clusters > 1 else 99
        ch  = calinski_harabasz_score(X_sc, labels) if n_clusters > 1 else 0

        results[name] = {
            "model": mdl, "labels": labels,
            "n_clusters": n_clusters,
            "silhouette": sil,
            "davies_bouldin": db,
            "calinski_harabasz": ch,
            "time": round(time.time() - t0, 2),
        }

    # PCA for visualization
    pca = PCA(n_components=min(3, X_sc.shape[1]), random_state=42)
    coords = pca.fit_transform(X_sc)
    var_exp = pca.explained_variance_ratio_

    best = max(results, key=lambda k: results[k]["silhouette"])
    return results, best, coords, var_exp, best_k, X_sc


def compute_shap_importance(model, X, feature_names, n_samples=300):
    """Fallback permutation importance if SHAP not available"""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        X_sample = X[:n_samples] if len(X) > n_samples else X
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = np.abs(shap_values[1]) if len(shap_values) > 1 else np.abs(shap_values[0])
        importance = np.abs(shap_values).mean(axis=0)
        return pd.Series(importance, index=feature_names).sort_values(ascending=False)
    except:
        if hasattr(model, "feature_importances_"):
            return pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
        return None
