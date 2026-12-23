# Swiggy Care Co-pilot (student capstone)

A support agent that reads a customer's complaint, finds the order, predicts refund risk,
classifies the ticket, quotes the matching policy and routes it to a team.
**All data and policies are made up** for this project.

## How to run (Python 3.11 or 3.12 recommended)

Open a terminal inside this folder.

Windows:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python main.py
    python main.py serve

Linux / Mac:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python main.py
    python main.py serve

Then open http://127.0.0.1:8000 (API documentation: http://127.0.0.1:8000/docs). Stop with Ctrl+C.
Tests: `python tests/test_app.py`. Terminal chat: `python main.py chat`.

If Windows blocks the activate script, use Command Prompt instead of PowerShell.

## Flow

    message -> agent.py -> order ID known? no -> ask
                        -> category + urgency (ticket models)
                        -> refund risk (logistic regression)
                        -> policy search (TF-IDF) -> quote + route to team

## Files

| Part | File | Job |
|---|---|---|
| A | generate_data.py, data.py | make and clean data |
| B | features.py, train.py | refund risk model |
| C | train.py | ticket category and urgency |
| D | policy.py, policy.md | retrieve and quote policy |
| E | agent.py | combine everything, with memory |
| F | api.py, static/index.html | API and web page |
| - | config.py, inference.py, main.py | settings, prediction, entry point |

## Results (see reports/metrics.json and the confusion matrix images)

| Measure | Value |
|---|---|
| Refund model ROC-AUC (test) | 0.79 |
| Refund accuracy (test) / always saying "no refund" | 0.77 / 0.69 |
| Logistic regression vs with PCA (5-fold AUC) | 0.79 vs 0.68 |
| Ticket category, template test set | 1.00 (too easy, not real performance) |
| Ticket category, 20 separately written sentences | 0.50 at first, 0.95 after adding training phrases |

The 0.95 is optimistic: training phrases were added after seeing the first score.

## Questions you may be asked

**Why logistic regression?** The data is a small table, it is fast, and its weights can be explained.

**Why not use PCA?** I tried it. AUC fell from 0.79 to 0.68. There are only 9 features, and PCA
keeps the directions with most variance, not the ones that best predict refunds.

**Why ROC-AUC and not only accuracy?** Only about 31% of orders ask for a refund, so always saying
"no" already gives about 69% accuracy.

**What is data leakage and how did you avoid it?** Test information reaching training. The median
and scaling are learned from training rows only, and duplicate sentences are removed before splitting.

**What is TF-IDF?** It gives a word (here, groups of 3-5 letters) a high weight if it is frequent in
one message but rare across all messages. Letter groups cope with spelling mistakes.

**Why is ticket accuracy 100%?** The test sentences come from the same templates as training.
That is why I also tested separately written sentences.

**Is this RAG?** Only the retrieval half. There is no LLM writing answers; the policy is quoted
exactly, so the agent cannot invent rules. No API key or token cost.

**Where is the memory?** A dictionary per session in agent.py. It is lost when the server restarts.

## Limits and next steps

- Synthetic data, so the scores say nothing about real customers.
- TF-IDF matches words, not meaning. Sentence embeddings would be the next improvement.
- No login or database: anyone who knows an order ID can raise a ticket on it.
- Refund risk only decides who reviews a ticket. It never rejects a customer.
