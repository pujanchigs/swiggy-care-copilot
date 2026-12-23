"""Part B and Part C: train the refund model and the ticket classifiers."""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from data_unseen_tickets import UNSEEN
from features import build_features


def save_confusion(y_true, y_pred, name):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, xticks_rotation=45, cmap="Blues")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / f"confusion_{name}.png", dpi=110)
    plt.close()


def train_refund(metrics):
    df = pd.read_csv(config.DATA_DIR / "orders_clean.csv")
    X, y = build_features(df), df["refund_requested"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)

    def pipeline(*extra):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), *extra,
                             LogisticRegression(max_iter=1000))

    plain, with_pca = pipeline(), pipeline(PCA(n_components=5))
    for label, model in (("logreg", plain), ("pca5_logreg", with_pca)):
        metrics[f"refund_cv_auc_{label}"] = cross_val_score(
            model, X_train, y_train, cv=5, scoring="roc_auc").mean()

    plain.fit(X_train, y_train)
    prob = plain.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics["refund_test_auc"] = roc_auc_score(y_test, prob)
    metrics["refund_test_accuracy"] = accuracy_score(y_test, pred)
    metrics["refund_test_f1"] = f1_score(y_test, pred)
    metrics["refund_majority_baseline_accuracy"] = max(y_test.mean(), 1 - y_test.mean())
    save_confusion(y_test, pred, "refund")
    joblib.dump(plain, config.MODEL_DIR / "refund.joblib")


def train_text(target, metrics):
    df = pd.read_csv(config.DATA_DIR / "tickets_clean.csv")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df[target], test_size=config.TEST_SIZE, stratify=df[target], random_state=config.SEED)
    # character n-grams still work when the customer makes spelling mistakes
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
                          LogisticRegression(max_iter=1000, C=5, class_weight="balanced"))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics[f"{target}_test_accuracy"] = accuracy_score(y_test, pred)
    metrics[f"{target}_test_macro_f1"] = f1_score(y_test, pred, average="macro")
    print(f"\n--- {target} ---\n{classification_report(y_test, pred)}")
    save_confusion(y_test, pred, target)
    if target == "category":
        texts, labels = zip(*UNSEEN)
        probs = model.predict_proba(texts)
        guess = model.classes_[probs.argmax(axis=1)]
        sure = probs.max(axis=1) >= config.MIN_CONFIDENCE
        metrics["unseen_accuracy"] = accuracy_score(labels, guess)
        metrics["unseen_answered_wrongly"] = ((guess != labels) & sure).mean()
        metrics["unseen_agent_asks_again"] = (~sure).mean()
    joblib.dump(model, config.MODEL_DIR / f"{target}.joblib")


def main():
    metrics = {}
    train_refund(metrics)
    train_text("category", metrics)
    train_text("urgency", metrics)
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
