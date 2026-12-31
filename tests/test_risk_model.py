import json

from app.config import ROOT
from app.risk import RiskModel, normalise


def test_model_reads_words_and_pairs(tmp_path):
    model = RiskModel({"refund": [1.0, 2.0], "refund policy": [1.0, -9.0]}, intercept=-1.0, threshold=0.5)
    model.save(tmp_path / "m.json")
    model = RiskModel.load(tmp_path / "m.json")
    assert model.is_action("Refund me")
    assert not model.is_action("refund policy?")
    assert not model.is_action("")


def test_placeholders_and_curly_quotes_are_normalised():
    assert normalise("I’d cancel {{Order Number}}") == "i'd cancel"


def test_published_results_beat_the_keyword_rules():
    report = json.loads((ROOT / "risk_model" / "report.json").read_text())["banking77_test"]
    assert report["model"]["caught"] > report["keywords"]["caught"]
    assert report["model"]["false_alarms"] < report["keywords"]["false_alarms"]
