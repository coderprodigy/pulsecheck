"""The PulseCheck model. Run `python model.py` to check how good it is."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# What the numbers in heart.csv mean. In this version of the dataset the
# target is 0 for heart disease and 1 for healthy.
SEX = {"Female": 0, "Male": 1}
CHEST_PAIN = {
    "No symptoms": 0,
    "Atypical angina": 1,
    "Pain that is not angina": 2,
    "Typical angina": 3,
}
REST_ECG = {"Normal": 1, "Thickened left ventricle": 0, "ST-T wave change": 2}
SLOPE = {"Going up": 2, "Flat": 1, "Going down": 0}
THAL = {"Normal": 2, "Fixed defect": 1, "Reversible defect": 3}

CATEGORIES = ["cp", "restecg", "slope", "thal"]
NUMBERS = ["age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca"]


def load_data(path="heart.csv"):
    df = pd.read_csv(path).drop_duplicates()
    # These two codes stand for a missing value, not a real reading.
    df["ca"] = df["ca"].where(df["ca"] != 4)
    df["thal"] = df["thal"].where(df["thal"] != 0)
    return df[NUMBERS + CATEGORIES], (df["target"] == 0).astype(int)


def build_model():
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORIES),
    ])
    return make_pipeline(prepare, LogisticRegression(C=0.3, max_iter=1000))


def evaluate():
    X, y = load_data()
    folds = RepeatedStratifiedKFold(n_splits=10, n_repeats=10, random_state=0)
    return cross_validate(build_model(), X, y, cv=folds, scoring=["accuracy", "recall", "roc_auc"])


if __name__ == "__main__":
    scores = evaluate()
    print("10 fold cross validation, repeated 10 times")
    for name in ["accuracy", "recall", "roc_auc"]:
        print(f"{name:>9}: {scores['test_' + name].mean():.3f}")
