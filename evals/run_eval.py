"""
Measure the assistant with real models. Needs Ollama running.

    python -m evals.run_eval                  the model set in .env, or llama3
    python -m evals.run_eval --model llama3.2 any other installed model

Writes evals/results/<model>.json. Three questions are asked:

1. Requests: how many customers wanting an action are recognised? The language
   model files a request; the classifier only makes the app offer request buttons.
2. Routing and retrieval: right topic, and right document in the top results?
3. Answers: how often is a reply withheld, and how long does a reply take?
"""

import argparse
import json
import re
import statistics
import tempfile
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from app.config import Settings
from app.graph import connect_models
from app.guards import wants_action
from app.nodes import Nodes
from app.replies import FALLBACK
from app.store import Store

HERE = Path(__file__).parent
CASES = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
PHRASES = json.loads((HERE / "risk_phrases.json").read_text(encoding="utf-8"))


def tally(name: str, truth: list[bool], flagged: list[bool]) -> dict:
    caught = sum(t and f for t, f in zip(truth, flagged))
    false_alarms = sum(f and not t for t, f in zip(truth, flagged))
    print(f"  {name:<16} caught {caught}/{sum(truth)}   false alarms {false_alarms}/{len(truth) - sum(truth)}")
    return {"caught": caught, "requests": sum(truth), "false_alarms": false_alarms, "questions": len(truth) - sum(truth)}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=Settings().llm_model)
    settings = replace(Settings(), llm_model=parser.parse_args().model)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        llm, retriever = connect_models(settings)
        nodes = Nodes(llm, retriever, Store(f"{folder}/eval.db"))
        report = {"model": settings.llm_model, "embeddings": settings.embed_model, "date": date.today().isoformat()}

        messages = [c["query"] for c in CASES] + PHRASES["action"] + PHRASES["no_action"]
        truth = [c["action"] != "none" for c in CASES]
        truth += [True] * len(PHRASES["action"]) + [False] * len(PHRASES["no_action"])

        routes, llm_flags = [], []
        for text in messages:
            routes.append(nodes.router({"messages": [HumanMessage(text)]}))
            llm_flags.append(routes[-1]["action"] != "none")
        print(f"\nRequests that need a supervisor ({settings.llm_model})")
        report["requests"] = {
            "language_model": tally("language model", truth, llm_flags),
            "classifier": tally("classifier", truth, [wants_action(t) for t in messages]),
            "either": tally("either", truth, [r["action"] != "none" or r["offer_request"] for r in routes]),
        }
        for text, wanted, route in zip(messages, truth, routes):
            if wanted and route["action"] == "none" and not route["offer_request"]:
                print(f"    missed: {text}")

        correct = sum(r["intent"] == c["intent"] for r, c in zip(routes, CASES))
        print(f"\nTopic            {correct}/{len(CASES)}")
        sourced = [c for c in CASES if c["source"]]
        hits = sum(c["source"] in {d.metadata["source"] for d in retriever.invoke(c["query"])} for c in sourced)
        print(f"Right document   {hits}/{len(sourced)} in the top {settings.top_k}")
        report |= {"topic": [correct, len(CASES)], "retrieval": [hits, len(sourced)]}

        seconds, withheld = [], 0
        for case in sourced:
            start = time.perf_counter()
            result = nodes.answer({"messages": [HumanMessage(case["query"])], "intent": case["intent"]})
            seconds.append(time.perf_counter() - start)
            withheld += result["messages"][0].text == FALLBACK
        print(f"Withheld replies {withheld}/{len(sourced)}")
        print(f"Time per reply   {statistics.median(seconds):.1f}s median")
        report |= {"withheld": [withheld, len(sourced)], "median_seconds": round(statistics.median(seconds), 2)}

    out = HERE / "results" / f"{re.sub(r'[^A-Za-z0-9.-]+', '-', settings.llm_model)}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
