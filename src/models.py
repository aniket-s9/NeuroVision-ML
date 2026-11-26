"""
Model Definitions Module.
Implements Baseline, Advanced, and Ensemble classifiers using Scikit-Learn Pipelines.
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, AdaBoostClassifier,
    BaggingClassifier, VotingClassifier, StackingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC
from src.config import RANDOM_STATE

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_baseline_models():
    """
    Construct baseline classification pipelines.
    Applies StandardScaler to distance-sensitive models (Logistic Regression, KNN, GaussianNB).
    Decision tree remains unscaled.
    """
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE))
        ]),
        "Gaussian Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ])
    }


def get_advanced_models():
    """
    Construct advanced non-linear and boosting models.
    """
    models = {
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        "Extra Trees": Pipeline([
            ("model", ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        "Gradient Boosting": Pipeline([
            ("model", GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=5, random_state=RANDOM_STATE))
        ]),
        "AdaBoost": Pipeline([
            ("model", AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
        ]),
        "HistGradientBoosting": Pipeline([
            ("model", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=RANDOM_STATE))
        ])
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = Pipeline([
            ("model", XGBClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=6,
                random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
            ))
        ])

    return models


def get_ensemble_models():
    """
    Construct ensemble pipelines: Voting, Bagging, and Stacking.
    """
    # Outer VotingClassifier/StackingClassifier parallelize with n_jobs=-1;
    # keep base estimator n_jobs=1 to prevent nested threading races.
    voting_estimators = [
        ("rf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1)),
        ("et", ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1)),
        ("hgb", HistGradientBoostingClassifier(max_iter=200, random_state=RANDOM_STATE))
    ]

    hard_voting = VotingClassifier(estimators=voting_estimators, voting="hard", n_jobs=-1)
    soft_voting = VotingClassifier(estimators=voting_estimators, voting="soft", n_jobs=-1)

    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    )

    stacking_estimators = [
        ("lr", Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))])),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1)),
        ("et", ExtraTreesClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1))
    ]
    stacking = StackingClassifier(
        estimators=stacking_estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        cv=5, n_jobs=-1
    )

    return {
        "Hard Voting": hard_voting,
        "Soft Voting": soft_voting,
        "Bagging (DT)": bagging,
        "Stacking (LR+RF+ET)": stacking
    }
