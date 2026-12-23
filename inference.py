"""Load the saved models and make predictions."""
import joblib
import pandas as pd

import config
from features import build_features


class Predictor:
    def __init__(self):
        self.refund = joblib.load(config.MODEL_DIR / "refund.joblib")
        self.category = joblib.load(config.MODEL_DIR / "category.joblib")
        self.urgency = joblib.load(config.MODEL_DIR / "urgency.joblib")
        orders = pd.read_csv(config.DATA_DIR / "orders_clean.csv")
        self.orders = orders.set_index("order_id", drop=False)

    def get_order(self, order_id: str):
        return self.orders.loc[order_id] if order_id in self.orders.index else None

    def refund_risk(self, order: pd.Series):
        prob = float(self.refund.predict_proba(build_features(order.to_frame().T.infer_objects()))[0, 1])
        level = "high" if prob >= config.HIGH_RISK else "medium" if prob >= config.MEDIUM_RISK else "low"
        return round(prob, 3), level

    def classify(self, text: str):
        text = text.lower().strip()
        probs = self.category.predict_proba([text])[0]
        best = probs.argmax()
        return (str(self.category.classes_[best]), float(probs[best]),
                str(self.urgency.predict([text])[0]))
