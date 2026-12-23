"""Part D: find the right policy and quote it word for word (simple retrieval, the R in RAG)."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config


def load_policies():
    """One chunk per policy."""
    text = config.POLICY_FILE.read_text(encoding="utf-8")
    pattern = r"^## (P\d+) \| (\w+) \| (.+?)\n(.+?)(?=\n## |\Z)"
    return [{"id": i, "category": c, "title": t.strip(), "text": b.strip()}
            for i, c, t, b in re.findall(pattern, text, flags=re.M | re.S)]


class PolicyRetriever:
    def __init__(self):
        self.policies = load_policies()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform(f"{p['title']} {p['text']}" for p in self.policies)

    def search(self, query: str, category: str, top_k: int = 2):
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        allowed = [i for i, p in enumerate(self.policies) if p["category"] == category]
        best = sorted(allowed, key=lambda i: scores[i], reverse=True)[:top_k]
        return [self.policies[i] for i in best]
