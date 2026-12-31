"""Every message about an action. Fixed wording, filled in from the database."""

NAMES = {
    "refund": "refund request",
    "cancel": "cancellation request",
    "close_account": "account closure request",
    "other": "request",
}

FALLBACK = (
    "I don't have a verified answer to that, and I don't want to give you incorrect details. "
    "Please contact our support team directly."
)


def request_sent(action: str, is_new: bool) -> str:
    name = NAMES[action]
    if not is_new:
        return f"Your {name} is already with a supervisor. Nothing has changed on your account yet."
    return (
        f"I've sent your {name} to a supervisor, who will decide on it. "
        "Nothing has changed on your account yet. The decision will appear here."
    )


def decision(request: dict, period_ends) -> str:
    name, note = NAMES[request["action"]], request["note"].strip()
    if request["status"] == "rejected":
        text = f"A supervisor reviewed your {name} and could not approve it."
    else:
        text = f"A supervisor approved your {name}."
        if request["action"] == "refund" and request["amount"]:
            text += f" Refund amount: ${request['amount']:,.2f}."
        elif request["action"] == "cancel":
            text += f" You keep access until {period_ends:%d %B %Y}."
    return f"{text} Note from the supervisor: {note}" if note else text
