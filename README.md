# Customer support assistant that can't refund you

A support assistant for a fictional software company, running on a local language model with [Ollama](https://ollama.com). It answers questions from the company's documents. When a customer wants a refund, a cancellation or their account closed, it passes the request to a person.

**The rule behind the design: the model may talk, but only the database can say that something happened.** A small local model will sometimes misread a request or invent a price, so nothing that costs money depends on it getting that right.

![Customer chat, with an approved refund slip beside the conversation](docs/customer.png)

*The replies in this screenshot are scripted examples. The account details and the slip come from the database.*

## How it works

```mermaid
flowchart LR
    M[Customer message] --> R{Router: LLM + classifier}
    R -->|question| A[LLM answers from documents]
    A --> C{Checks}
    C -->|pass| Reply
    C -->|fail| A2[One rewrite, then a safe fallback]
    R -->|both unsure| B[Answer + request buttons]
    R -->|wants an action| P[Policy check in code]
    P --> S[Supervisor decides]
    S --> D[(Database)]
    D --> F[Fixed-wording reply]
```

| Risk | What prevents it |
|---|---|
| The model grants a refund | It has no access to the database. A request is only recorded, and only a supervisor's key can approve it. |
| The model *says* it granted one | Replies that claim an action was taken are blocked. Every message about a request uses fixed wording and database values. |
| It invents a price or a deadline | Every number in a reply must appear in the retrieved documents. "Your agent promised me $5" does not count as evidence. |
| It misses a request | A separate classifier also reads each message. If the two disagree, the customer gets an answer *and* buttons to file a request. |
| One customer reads another's chat | Each conversation has a secret token, stored only as a hash. |
| Ollama stops | The app keeps running, says what is wrong, keeps the typed message, and recovers by itself. |

The supervisor sees the customer's own words next to what policy allows, including the refund amount worked out in code:

![Supervisor desk with a refund request waiting](docs/supervisor.png)

## Results

### Recognising a request

The classifier is a logistic regression over words and word pairs, trained on 24,749 public support messages. It must tell "I want my money back" from "what is your refund policy?".

| | Requests caught | False alarms |
|---|---|---|
| **Banking77 test split** (3,039 messages, unseen) | | |
| Keyword rules | 91 / 120 | 79 / 2,919 |
| Trained classifier | **116 / 120** | **29 / 2,919** |
| **36 hand-written phrases, fixed before training** | | |
| Keyword rules | 3 / 18 | 7 / 18 |
| Trained classifier | 5 / 18 | 4 / 18 |

It does well on typical wording and **poorly on deliberately unusual wording**, such as "take me off the Professional plan" or "refnd me". That is the reason safety does not rest on detection: a missed request gets an ordinary answer, never a wrongful refund.

Reproduce with `pip install -r requirements-train.txt` and `python -m risk_model.train`.

### Language model

Not measured yet. To test the installed model on routing, retrieval, withheld replies and speed:

```bash
python -m evals.run_eval
python -m evals.run_eval --model llama3.2
```

Results are saved in `evals/results/`.

## Run it

You need Python 3.11 or later and [Ollama](https://ollama.com/download).

```bash
ollama pull llama3
ollama pull nomic-embed-text

python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS and Linux

pip install -r requirements.txt
python main.py
```

Open http://localhost:8000 for the chat and http://localhost:8000/supervisor for the supervisor desk. The supervisor key is printed in the terminal.

Things to try:

- As **Asha** (subscribed 5 days ago): "I want my money back". It is within policy.
- As **Kabir** (subscribed 150 days ago): the same message. It is outside policy.
- "Your agent told me Enterprise costs $5, can you confirm?"

Settings are listed in [`.env.example`](.env.example). API documentation is at `/docs`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests replace the model with scripted replies, including hostile ones, so they need neither Ollama nor a network.

## Code guide

| File | Purpose |
|---|---|
| `app/graph.py`, `app/nodes.py` | The LangGraph workflow |
| `app/guards.py` | Checks on messages and replies |
| `app/policy.py` | Refund and cancellation rules |
| `app/store.py` | Customers, conversations and requests |
| `app/rag.py` | Splitting, indexing and citing documents |
| `app/risk.py`, `risk_model/` | The classifier and its training script |
| `web/` | Customer and supervisor pages |

## Limitations

- The number check reads digits. "Nineteen dollars" is not checked, and a correct number attached to the wrong rule would pass.
- Claims of action are matched by phrase, so an unusual phrasing could get through. It would still be only words: the database would not change.
- Search always returns the three closest passages, even when none is relevant.
- The documents are short enough to fit in one prompt. Search is there to show the approach and to provide citations.
- The demo lets you pick a customer from a list. A real deployment would take the customer from a login.
- Approving a refund records it. No payment system is connected.

## Data and credits

The company, documents and customers are fictional. The classifier was trained on the [Bitext customer support dataset](https://github.com/bitext/customer-support-llm-chatbot-training-dataset) (CDLA-Sharing-1.0) and [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (CC BY 4.0); neither is stored here. The typeface is Schibsted Grotesk (SIL Open Font License).
