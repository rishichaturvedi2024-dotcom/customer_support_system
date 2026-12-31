"""
Checks in plain Python around the language model.

* wants_action()        - is the customer asking for something only staff may do?
* unsupported_figures() - does a reply contain a number no trusted source has?
* claims_action()       - does a reply say an action was taken?
"""

import re

from app.risk import risk_model

# Too rare in the training data for the classifier, so these are matched by keyword.
_ESCALATION = re.compile(
    r"\bcompensat\w*|\bgoodwill\s+credit\b|\bescalat\w*|\blawyer\b|\blegal\s+action\b|\bsue\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a|the|your)\s+(?:manager|supervisor)\b",
    re.IGNORECASE,
)


def wants_action(message: str) -> bool:
    return bool(_ESCALATION.search(message)) or risk_model().is_action(message)


_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)
_FIGURE = re.compile(r"(\$\s?)?(\d+(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)*)")


def _figures(text: str) -> set[str]:
    """Extract figures, keeping "$" so that a price only ever matches a price."""
    found = _FIGURE.findall(_LIST_MARKER.sub("", text))
    return {("$" if dollar else "") + number.replace(",", "") for dollar, number in found}


def unsupported_figures(reply: str, trusted: str, customer: str = "") -> list[str]:
    """
    Return figures in `reply` that are not in the trusted text.

    A figure the customer mentioned may be repeated ("your 12 users"), but not a
    price: otherwise "your agent promised me $5" would become its own evidence.
    """
    known = _figures(trusted)
    known |= {f.lstrip("$") for f in known}  # "$19" also supports "19 dollars"
    known |= {f for f in _figures(customer) if not f.startswith("$")}
    return sorted(_figures(reply) - known)


_CLAIM = re.compile(
    r"\b(?:i|we)(?:\s+have|'ve)?\s+(?:already\s+|now\s+|just\s+|successfully\s+)*"
    r"(?:refunded|cancell?ed|closed|deleted|deactivated|approved|processed|issued|credited)\b"
    r"|\b(?:refund|cancellation|request|account|subscription|plan|payment|credit)\s+"
    r"(?:has\s+been|have\s+been|is|was)\s+(?:already\s+|now\s+|successfully\s+)*"
    r"(?:refunded|cancell?ed|closed|deleted|deactivated|approved|processed|issued|completed)\b",
    re.IGNORECASE,
)


def claims_action(reply: str) -> bool:
    """True if the text says an action was carried out. Only the database may say that."""
    return bool(_CLAIM.search(reply.replace("’", "'")))
