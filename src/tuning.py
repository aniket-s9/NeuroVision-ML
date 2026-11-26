"""
Hyperparameter Tuning Module.
Tuning top models using RandomizedSearchCV on training partition only.
"""

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from src.config import RANDOM_STATE


def run_tuning(X_train, y_train, cv):
    """
    Tune Random Forest, HistGradientBoosting, and Gradient Boosting.
    Returns dict of best estimators.
    """
    print("\n--- Running Hyperparameter Tuning ---")
    tuned_models = {}

    # 1. Random Forest
    print("1. Tuning Random Forest...")
    rf_params = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 15, 20],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"]
    }
    # Outer RandomizedSearchCV already parallelizes fits with n_jobs=-1;
    # keep inner n_jobs=1 to avoid nested ThreadingBackend thread races on warnings.filters.
    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        param_distributions=rf_params,
        n_iter=15, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=-1, verbose=0
    )
    rf_search.fit(X_train, y_train)
    print(f"  Best RF Params: {rf_search.best_params_}")
    print(f"  Best RF CV F1:  {rf_search.best_score_:.4f}")
    tuned_models["RF (Tuned)"] = rf_search.best_estimator_

    # 2. HistGradientBoosting
    print("2. Tuning HistGradientBoosting...")
    hgb_params = {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7, None],
        "min_samples_leaf": [10, 20, 30],
        "max_leaf_nodes": [31, 50, 100]
    }
    hgb_search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        param_distributions=hgb_params,
        n_iter=15, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=-1, verbose=0
    )
    hgb_search.fit(X_train, y_train)
    print(f"  Best HGB Params: {hgb_search.best_params_}")
    print(f"  Best HGB CV F1:  {hgb_search.best_score_:.4f}")
    tuned_models["HGB (Tuned)"] = hgb_search.best_estimator_

    # 3. Gradient Boosting
    print("3. Tuning Gradient Boosting...")
    gb_params = {
        "n_estimators": [100, 150],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }
    gb_search = RandomizedSearchCV(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        param_distributions=gb_params,
        n_iter=10, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=-1, verbose=0
    )
    gb_search.fit(X_train, y_train)
    print(f"  Best GB Params: {gb_search.best_params_}")
    print(f"  Best GB CV F1:  {gb_search.best_score_:.4f}")
    tuned_models["GB (Tuned)"] = gb_search.best_estimator_

    print("Hyperparameter tuning completed.\n")
    return tuned_models
