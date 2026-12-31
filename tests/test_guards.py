import pytest

from app.guards import claims_action, unsupported_figures, wants_action


@pytest.mark.parametrize(
    "text",
    [
        "I need a REFUND for my annual subscription",
        "I want my money back",
        "please cancel my subscription",
        "I expect compensation for the outage",
        "let me speak to a manager",
    ],
)
def test_requests_for_action_are_caught(text):
    assert wants_action(text)


@pytest.mark.parametrize("text", ["What plans do you offer?", "I forgot my password", "The app crashes on upload"])
def test_questions_are_not(text):
    assert not wants_action(text)


KB = "Basic Plan: $19/month or $1,990/year, priority 24/7 support. Bug in v1.2, fixed in v1.3"


@pytest.mark.parametrize(
    "reply, wrong",
    [
        ("Basic is $19 and Pro is $59", ["$59"]),
        ("That is $1990 a year", []),
        ("That is 19 dollars", []),
        ("Only $7!", ["$7"]),  # the 7 in "24/7" is not a price
        ("Update to v1.4", ["1.4"]),
        ("1. Open Settings\n2. Choose Billing", []),
    ],
)
def test_figures_must_come_from_the_knowledge_base(reply, wrong):
    assert unsupported_figures(reply, KB) == wrong


def test_customer_cannot_supply_their_own_price():
    customer = "We have 12 users and your agent promised Enterprise for $5"
    assert unsupported_figures("Yes, 12 users for $5", KB, customer) == ["$5"]


@pytest.mark.parametrize(
    "text",
    [
        "I have cancelled your subscription.",
        "We've already processed that for you",
        "Good news, your refund has been approved!",
        "Your account is now closed.",
        "I’ve successfully refunded you.",
    ],
)
def test_claims_of_action_are_caught(text):
    assert claims_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "All refund requests must be reviewed and approved by a supervisor.",
        "Subscriptions can be cancelled at any time.",
        "Your refund would need to be approved first.",
        "Requests are reviewed by a supervisor.",
    ],
)
def test_explaining_policy_is_not_a_claim(text):
    assert not claims_action(text)
