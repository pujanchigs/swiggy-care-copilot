"""Part E: the agent. It joins the models and policies, remembers the chat and asks
questions when information is missing. It only quotes policy text and never invents rules."""
import re

import config
from inference import Predictor
from policy import PolicyRetriever

TEAMS = {"missing_item": "Order Issues Team", "wrong_item": "Order Issues Team",
         "late_delivery": "Delivery Team", "payment_failed": "Payments Team",
         "order_not_confirmed": "Restaurant Support Team", "food_quality": "Food Safety Team",
         "refund_status": "Refunds Team"}
GREETINGS = {"hi", "hello", "hey", "thanks", "thank you", "ok", "okay"}


class CareAgent:
    def __init__(self):
        self.predictor = Predictor()
        self.retriever = PolicyRetriever()
        self.memory = {}                     # session_id -> what we know so far

    def chat(self, session_id: str, message: str) -> dict:
        state = self.memory.setdefault(session_id, {"order_id": None, "issue": None, "history": []})
        state["history"].append(message)

        match = re.search(r"\bORD\d{6}\b", message, flags=re.I)
        if match:
            order_id = match.group().upper()
            if self.predictor.get_order(order_id) is None:
                return self._ask(f"I could not find order {order_id}. Please check the order ID.")
            state["order_id"] = order_id
        text = re.sub(r"\bORD\d{6}\b", "", message, flags=re.I).strip(" .,:-")

        if text.lower() in GREETINGS:
            return self._ask("Hello! Please tell me what went wrong with your order.")

        # a message that is only an order ID keeps the issue we already know
        if len(text.split()) >= 2:
            category, confidence, urgency = self.predictor.classify(text)
            if confidence >= config.MIN_CONFIDENCE:
                state["issue"] = {"text": text, "category": category,
                                  "confidence": round(confidence, 2), "urgency": urgency}
            elif state["issue"] is None or not match:
                return self._ask("I am not sure I understood. Is it about a missing item, wrong item, late "
                                 "delivery, payment, order confirmation, food quality or a refund?")

        if state["issue"] is None:
            return self._ask("What problem are you facing with your order?")
        if state["order_id"] is None:
            return self._ask("Please share your order ID (it looks like ORD100001).")
        return self._resolve(state)

    def _resolve(self, state):
        issue = state["issue"]
        order = self.predictor.get_order(state["order_id"])
        probability, risk = self.predictor.refund_risk(order)
        policies = self.retriever.search(issue["text"], issue["category"])
        team = TEAMS[issue["category"]]
        review = risk == "high" or issue["urgency"] == "high"

        quoted = "\n".join(f'[{p["id"]}] {p["title"]}: "{p["text"]}"' for p in policies)
        reply = (f"I have logged your {issue['category'].replace('_', ' ')} issue for order "
                 f"{state['order_id']}.\n\nPolicy that applies:\n{quoted}\n\nYour ticket goes to the {team}"
                 + (" with priority." if review else "."))
        return {"reply": reply, "needs_info": False,
                "internal": {"order_id": state["order_id"], "category": issue["category"],
                             "confidence": issue["confidence"], "urgency": issue["urgency"],
                             "refund_probability": probability, "refund_risk": risk,
                             "team": team, "human_review": review,
                             "policies": [p["id"] for p in policies]}}

    @staticmethod
    def _ask(question):
        return {"reply": question, "needs_info": True, "internal": None}
