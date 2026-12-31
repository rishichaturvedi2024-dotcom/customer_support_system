"""
A small classifier that tells "refund me" from "what is your refund policy?".

It is a TF-IDF logistic regression trained by risk_model/train.py and stored as
JSON, so running it needs no machine learning library and cannot break when
scikit-learn changes version.
"""

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

MODEL_PATH = Path(__file__).with_name("risk_model.json")
_WORD = re.compile(r"[a-z']+")


def normalise(text: str) -> str:
    """Lower-case, and drop dataset placeholders such as {{Order Number}}."""
    return re.sub(r"\{\{.*?\}\}", " ", text).replace("’", "'").lower().strip()


@dataclass
class RiskModel:
    terms: dict[str, list[float]]  # term -> [idf, weight]
    intercept: float
    threshold: float

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "RiskModel":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), separators=(",", ":")), encoding="utf-8")

    def probability(self, text: str) -> float:
        words = _WORD.findall(normalise(text))
        counts = Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])
        values = {t: (1 + math.log(n)) * self.terms[t][0] for t, n in counts.items() if t in self.terms}
        length = math.sqrt(sum(v * v for v in values.values())) or 1.0
        z = self.intercept + sum(v / length * self.terms[t][1] for t, v in values.items())
        return 1 / (1 + math.exp(-z))

    def is_action(self, text: str) -> bool:
        return self.probability(text) >= self.threshold


@lru_cache(maxsize=1)
def risk_model() -> RiskModel:
    return RiskModel.load()
