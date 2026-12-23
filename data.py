"""Part A: clean the raw data. Missing numbers are filled later, inside the model pipeline,
so that the median is learned only from training rows (this avoids data leakage)."""
import pandas as pd

import config


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="order_id").copy()
    iso = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
    indian = pd.to_datetime(df["order_date"], format="%d/%m/%Y", errors="coerce")
    df["order_date"] = iso.fillna(indian).dt.strftime("%Y-%m-%d")
    df["city"] = df["city"].fillna("Unknown")
    return df


def clean_tickets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].str.lower().str.strip()
    # same sentence in both train and test would give a fake high score
    return df.drop_duplicates(subset="text")


def main():
    raw_orders = pd.read_csv(config.DATA_DIR / "orders.csv")
    raw_tickets = pd.read_csv(config.DATA_DIR / "tickets.csv")
    orders, tickets = clean_orders(raw_orders), clean_tickets(raw_tickets)
    orders.to_csv(config.DATA_DIR / "orders_clean.csv", index=False)
    tickets.to_csv(config.DATA_DIR / "tickets_clean.csv", index=False)
    print(f"Orders: {len(raw_orders)} -> {len(orders)} | Tickets: {len(raw_tickets)} -> {len(tickets)}")
    print(f"Refund rate: {orders['refund_requested'].mean():.1%}")


if __name__ == "__main__":
    main()
