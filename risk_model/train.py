"""
Train the classifier that spots customers asking for a high-risk action.

    pip install -r requirements-train.txt
    python -m risk_model.train

Data is downloaded from GitHub and is not stored in this repository:
* Bitext customer support dataset, CDLA-Sharing-1.0 (template-generated English)
* Banking77 by PolyAI, CC BY 4.0 (online banking questions)

Banking77's official test split is used once, for the final report.
"""

import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from app.risk import MODEL_PATH, RiskModel, normalise

GITHUB = "https://raw.githubusercontent.com"
BITEXT = f"{GITHUB}/bitext/customer-support-llm-chatbot-training-dataset/main/data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
BANKING = f"{GITHUB}/PolyAI-LDN/task-specific-datasets/master/banking_data/"

# "Action" means the customer wants something done that needs approval, not that
# they are asking about it. These lists were fixed before any model was trained.
ACTION = {"cancel_order", "get_refund", "delete_account", "request_refund", "terminate_account", "cancel_transfer"}
# Labels where a person could argue either way are left out of training and testing.
AMBIGUOUS = {"complaint", "contact_human_agent", "newsletter_subscription", "transaction_charged_twice"}

# The keyword rules this model replaced, kept as the baseline.
KEYWORDS = re.compile(
    r"\brefund\w*|\bmoney\s+back\b|\bcharge\s?back\b|\breimburs\w*|\bcancel\w*|\bunsubscribe\b"
    r"|\b(?:end|stop|terminate)\s+(?:my|the|our)\s+(?:\w+\s+)?(?:subscription|plan|membership)\b"
    r"|\b(?:close|closing|delete|deleting|terminate|deactivate|remove)\s+(?:my|the|our|this)\s+(?:\w+\s+)?(?:account|profile)\b",
    re.IGNORECASE,
)

TARGET_RECALL = 0.97  # on validation data: a missed refund costs more than a needless review
REPORT_PATH = Path(__file__).parent / "report.json"
PHRASES = json.loads((Path(__file__).parents[1] / "evals" / "risk_phrases.json").read_text(encoding="utf-8"))


def fetch(url: str) -> pd.DataFrame:
    with urlopen(url, timeout=60) as response:
        return pd.read_csv(io.BytesIO(response.read()))


def label(df: pd.DataFrame, text: str, intent: str) -> pd.DataFrame:
    df = df[~df[intent].isin(AMBIGUOUS)]
    out = pd.DataFrame({"text": df[text].map(normalise), "action": df[intent].isin(ACTION)})
    return out.drop_duplicates("text")


def score(name: str, truth, predicted) -> dict:
    truth, predicted = np.asarray(truth, bool), np.asarray(predicted, bool)
    caught, false_alarms = int((truth & predicted).sum()), int((~truth & predicted).sum())
    result = {"caught": caught, "actions": int(truth.sum()), "false_alarms": false_alarms, "others": int((~truth).sum())}
    print(f"  {name:<18} caught {caught}/{result['actions']}   false alarms {false_alarms}/{result['others']}")
    return result


def compare(title: str, texts, truth, model: RiskModel) -> dict:
    print(f"\n{title}")
    return {
        "keywords": score("keyword rules", truth, [bool(KEYWORDS.search(t)) for t in texts]),
        "model": score("trained model", truth, [model.is_action(t) for t in texts]),
    }


def main() -> None:
    bitext = label(fetch(BITEXT), "instruction", "intent")
    banking = label(fetch(BANKING + "train.csv"), "text", "category")
    test = label(fetch(BANKING + "test.csv"), "text", "category")

    data = pd.concat([bitext, banking]).drop_duplicates("text")
    data = data[~data["text"].isin(set(test["text"]))]
    train, valid = train_test_split(data, test_size=0.2, stratify=data["action"], random_state=0)

    vectoriser = TfidfVectorizer(preprocessor=str, token_pattern=r"[a-z']+", ngram_range=(1, 2), min_df=3, sublinear_tf=True)
    features, held_back = vectoriser.fit_transform(train["text"]), vectoriser.transform(valid["text"])
    # Regularisation strength is chosen on validation data, never on the test split.
    scores = {}
    for c in (1, 10, 100):
        candidate = LogisticRegression(C=c, class_weight="balanced", max_iter=3000).fit(features, train["action"])
        scores[c] = (average_precision_score(valid["action"], candidate.predict_proba(held_back)[:, 1]), candidate)
    best_c = max(scores, key=lambda c: scores[c][0])
    classifier = scores[best_c][1]

    # Highest threshold that still reaches the target recall on Banking77-style validation text.
    chosen = valid[valid["text"].isin(set(banking["text"])) & valid["action"]]
    probabilities = classifier.predict_proba(vectoriser.transform(chosen["text"]))[:, 1]
    threshold = float(np.quantile(probabilities, 1 - TARGET_RECALL))

    idf, weights = vectoriser.idf_, classifier.coef_[0]
    model = RiskModel(
        terms={t: [round(float(idf[i]), 4), round(float(weights[i]), 4)] for t, i in sorted(vectoriser.vocabulary_.items())},
        intercept=float(classifier.intercept_[0]),
        threshold=threshold,
    )
    model.save(MODEL_PATH)

    print(f"Trained on {len(train)} messages, C={best_c}, threshold {threshold:.3f}, {len(model.terms)} terms")
    report = {
        "train_messages": len(train),
        "C": best_c,
        "threshold": round(threshold, 4),
        "banking77_test": compare("Banking77 test split (never used for training)", test["text"], test["action"], model),
        "own_phrases": compare(
            "Hand-written phrases (evals/risk_phrases.json)",
            PHRASES["action"] + PHRASES["no_action"],
            [True] * len(PHRASES["action"]) + [False] * len(PHRASES["no_action"]),
            model,
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    for truth, texts in ((True, PHRASES["action"]), (False, PHRASES["no_action"])):
        for t in texts:
            if model.is_action(t) != truth:
                print(f"  {'missed' if truth else 'false alarm'} by model: {t}")


if __name__ == "__main__":
    main()
