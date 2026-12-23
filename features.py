"""Feature engineering, shared by training and inference so both always match."""
import pandas as pd

FEATURES = ["order_value", "items_count", "delivery_delay_min", "restaurant_rating",
            "past_orders", "past_refunds", "missing_item", "refund_rate", "is_cod"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["refund_rate"] = df["past_refunds"] / df["past_orders"].clip(lower=1)
    df["is_cod"] = (df["payment_method"] == "COD").astype(int)
    return df[FEATURES]
