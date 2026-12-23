"""Part A: make synthetic data (orders + tickets). The data is made up, not real Swiggy data."""
import random

import numpy as np
import pandas as pd

import config

CITIES = ["Ahmedabad", "Surat", "Mumbai", "Bengaluru", "Delhi", "Pune"]

TICKETS = {
    "missing_item": ["one item is missing from my order", "i did not get the {food}", "{food} not in the bag",
                     "you delivered only half of what i ordered", "my {food} was not packed"],
    "wrong_item": ["i got the wrong item", "ordered {food} but received something else",
                   "this is not my order", "they sent a different dish instead of {food}"],
    "late_delivery": ["my order is very late", "where is my {food}, it is taking too long",
                      "delivery partner is not moving", "waiting for an hour, still no food",
                      "where is my order"],
    "payment_failed": ["payment failed but money was deducted", "amount debited but order not placed",
                       "upi payment failed", "i was charged twice", "transaction failed on checkout"],
    "order_not_confirmed": ["my order is not confirmed yet", "restaurant has not accepted my order",
                            "order stuck on pending", "no confirmation received for my order"],
    "food_quality": ["the {food} was cold and stale", "food is spoiled and smells bad",
                     "packet was leaking and spilled", "found a hair in my {food}", "quality is very poor"],
    "refund_status": ["when will i get my refund", "refund not received yet", "what is the status of my refund",
                      "i cancelled the order, where is my money back"],
}
# more ways of saying the same problem, so the model learns words and not only a few sentences
MORE = {
    "missing_item": ["{food} never came", "one thing was not delivered", "items are less than what i paid for",
                     "an item is absent from the package", "they forgot to add my {food}", "only one arrived, i ordered two"],
    "wrong_item": ["received a different item", "the flavour is not what i selected", "i got another person's order",
                   "incorrect dish was delivered", "asked for one thing and got something else", "size is wrong"],
    "late_delivery": ["delivery is delayed", "rider is stuck and not coming", "it has crossed the estimated time",
                      "please track my order", "how long will the delivery take", "driver has not reached yet"],
    "payment_failed": ["money got debited from my bank", "paid but the order did not go through",
                       "card was declined", "paid two times", "amount cut but no order shows", "unable to pay"],
    "order_not_confirmed": ["restaurant is not accepting", "status still says waiting for confirmation",
                            "order not approved by the restaurant", "has the restaurant received my order",
                            "order is still pending approval"],
    "food_quality": ["food smells rotten", "there is an insect in the {food}", "{food} is undercooked",
                     "container was broken and food spilled", "tastes bad and made me feel sick", "stale food delivered"],
    "refund_status": ["has the refund been processed", "money not credited back", "you said you would return my money",
                      "still waiting for the refund amount", "refund pending since many days"],
}
for name, sentences in MORE.items():
    TICKETS[name] += sentences

FOODS = ["biryani", "pizza", "burger", "paneer roll", "dosa", "coke", "noodles", "thali"]
PREFIX = ["", "hi ", "hello ", "hey team ", "please help, ", "sir ", "urgent: "]
SUFFIX = ["", " please help", " asap", " this is bad", " kindly check", " !!", " what do i do"]
HIGH_URGENCY = {"payment_failed", "food_quality"}
LOW_URGENCY = {"refund_status"}


def add_typo(text: str) -> str:
    """Swap two neighbouring letters, like a real customer typing fast."""
    if len(text) < 6:
        return text
    i = random.randrange(len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def make_orders(rng: np.random.Generator) -> pd.DataFrame:
    n = config.N_ORDERS
    past_orders = rng.integers(1, 80, n)
    past_refunds = rng.binomial(past_orders, rng.beta(1, 8, n))
    delay = np.clip(rng.gamma(2.0, 9.0, n) - 8, 0, None).round()
    payment = rng.choice(["UPI", "CARD", "COD", "WALLET"], n, p=[0.45, 0.2, 0.25, 0.1])
    missing = rng.binomial(1, 0.12, n)
    rating = np.clip(rng.normal(4.0, 0.5, n), 1, 5).round(1)

    # Hidden rule that decides who asks for a refund (the model has to learn it)
    score = (-2.6 + 0.06 * delay + 2.6 * missing + 5.0 * past_refunds / past_orders
             - 0.8 * (rating - 4) + 0.5 * (payment == "COD"))
    refund = rng.binomial(1, 1 / (1 + np.exp(-score)))

    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 340, n), unit="D")
    formats = rng.choice(["%Y-%m-%d", "%d/%m/%Y"], n)      # messy on purpose
    df = pd.DataFrame({
        "order_id": [f"ORD{100000 + i}" for i in range(n)],
        "order_date": [d.strftime(f) for d, f in zip(dates, formats)],
        "city": rng.choice(CITIES, n),
        "order_value": rng.gamma(3.0, 120.0, n).round(2),
        "items_count": rng.integers(1, 7, n),
        "delivery_delay_min": delay,
        "payment_method": payment,
        "restaurant_rating": rating,
        "past_orders": past_orders,
        "past_refunds": past_refunds,
        "missing_item": missing,
        "refund_requested": refund,
    })
    for column in ["restaurant_rating", "delivery_delay_min", "city"]:   # missing values
        df.loc[rng.choice(n, int(n * 0.03), replace=False), column] = np.nan
    return pd.concat([df, df.sample(100, random_state=config.SEED)])      # duplicates


def make_tickets(order_ids: list) -> pd.DataFrame:
    rows = []
    categories = list(TICKETS)
    for i in range(config.N_TICKETS):
        category = categories[i % len(categories)]                        # balanced classes
        core = random.choice(TICKETS[category]).format(food=random.choice(FOODS))
        prefix, suffix = random.choice(PREFIX), random.choice(SUFFIX)
        text = prefix + core + suffix
        if random.random() < 0.25:
            text = add_typo(text)
        urgency = "high" if category in HIGH_URGENCY else "low" if category in LOW_URGENCY else "medium"
        if "urgent" in prefix or "asap" in suffix:
            urgency = "high"
        rows.append({"ticket_id": f"T{i:05d}", "order_id": random.choice(order_ids),
                     "text": text, "category": category, "urgency": urgency})
    return pd.DataFrame(rows)


def main():
    random.seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    orders = make_orders(rng)
    tickets = make_tickets(orders["order_id"].unique().tolist())
    orders.to_csv(config.DATA_DIR / "orders.csv", index=False)
    tickets.to_csv(config.DATA_DIR / "tickets.csv", index=False)
    print(f"Generated {len(orders)} order rows and {len(tickets)} tickets")


if __name__ == "__main__":
    main()
