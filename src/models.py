from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.model_selection import GridSearchCV, KFold


def reg_models():

    inner_cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    return {
        "baseline": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=20000)),
        "ridge_tuned": GridSearchCV(
            make_pipeline(StandardScaler(), Ridge()),
            param_grid={"ridge__alpha": [0.1, 1, 10, 100, 1000, 10000, 100000]},
            cv=inner_cv,
            scoring="r2"
        ),

        "lasso_tuned": GridSearchCV(
            make_pipeline(StandardScaler(), Lasso(max_iter=100000, tol=1e-4)),
            param_grid={"lasso__alpha": [0.1, 0.3, 1, 3, 10, 30, 100]},
            cv=inner_cv,
            scoring="r2"
        )
    }

def class_models():
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=5000)
        ),
        "svm": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=1.0)
        )
    }