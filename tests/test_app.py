"""Run after `python main.py`:   python tests/test_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient

from api import agent, app

client = TestClient(app)
order_id = agent.predictor.orders["order_id"].iloc[0]


def send(session, message):
    response = client.post("/chat", json={"session_id": session, "message": message})
    assert response.status_code == 200, response.text
    return response.json()


assert client.get("/health").json() == {"status": "ok"}
assert client.get("/").status_code == 200

# asks for the order ID, then remembers the problem
assert "order ID" in send("a", "one item is missing from my order")["reply"]
assert send("a", order_id)["internal"]["category"] == "missing_item"

cases = {"payment failed but money was deducted": "payment_failed",
         "my order is very late": "late_delivery",
         "the food was cold and stale": "food_quality",
         "when will i get my refund": "refund_status",
         "restaurant has not accepted my order": "order_not_confirmed",
         "i got the wrong item": "wrong_item"}
for n, (message, expected) in enumerate(cases.items()):
    result = send(f"s{n}", f"{message} {order_id}")
    assert result["internal"] and result["internal"]["category"] == expected, (message, result)

assert send("b", "hello")["needs_info"]
assert send("c", "asdf qwerty zxcv")["needs_info"]
assert "could not find" in send("d", "ORD999999 is late")["reply"]
assert client.post("/chat", json={"session_id": "e", "message": ""}).status_code == 422
print("All tests passed")
