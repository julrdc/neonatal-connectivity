from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor, DummyClassifier


def reg_models():
    return {
        "baseline": DummyRegressor(strategy="mean"),
        "ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),
        "lasso": make_pipeline(
            StandardScaler(),
            Lasso(alpha=0.01, max_iter=20000)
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