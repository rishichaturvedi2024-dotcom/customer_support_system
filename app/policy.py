"""
Company policy as code: what a customer is entitled to under data/policy.txt.

The result advises the supervisor. It never approves anything by itself.
"""

import calendar
from dataclasses import dataclass
from datetime import date, timedelta

FULL_REFUND_DAYS = 14
ANNUAL_REFUND_DAYS = 30


@dataclass(frozen=True)
class Customer:
    id: str
    name: str
    plan: str
    billing: str       # "monthly" or "annual"
    price: float       # per billing period
    started_on: date
    renewed_on: date   # equals started_on until the first renewal
    status: str = "active"

    @property
    def period_ends(self) -> date:
        months = 12 if self.billing == "annual" else 1
        index = self.renewed_on.month - 1 + months
        year, month = self.renewed_on.year + index // 12, index % 12 + 1
        return date(year, month, min(self.renewed_on.day, calendar.monthrange(year, month)[1]))


@dataclass(frozen=True)
class Assessment:
    within_policy: bool | None  # None: policy leaves it to the supervisor
    explanation: str
    amount: float = 0.0


def assess(customer: Customer, action: str, today: date) -> Assessment:
    if customer.status != "active" and action in ("refund", "cancel", "close_account"):
        return Assessment(None, f"The account is already marked '{customer.status}'. Check before acting.")

    if action == "refund":
        age = (today - customer.started_on).days
        if age <= FULL_REFUND_DAYS:
            return Assessment(True, f"Subscribed {age} days ago, inside the {FULL_REFUND_DAYS}-day full refund period.", customer.price)
        since = (today - customer.renewed_on).days
        renewed = customer.renewed_on != customer.started_on
        if customer.billing == "annual" and renewed and since <= ANNUAL_REFUND_DAYS:
            total = (customer.period_ends - customer.renewed_on).days
            amount = round(customer.price * (total - since) / total, 2)
            return Assessment(True, f"Annual plan renewed {since} days ago, inside the {ANNUAL_REFUND_DAYS}-day pro-rata period.", amount)
        return Assessment(False, f"Subscribed {age} days ago and outside every refund period.")

    if action == "cancel":
        return Assessment(True, f"Can be cancelled at any time. Access would end on {customer.period_ends:%d %B %Y}.")
    if action == "close_account":
        return Assessment(None, "Account closure always needs a supervisor's decision.")
    return Assessment(None, "The request doesn't match a standard action. Read the message and decide.")


def days_ago(days: int, today: date) -> date:
    return today - timedelta(days=days)
