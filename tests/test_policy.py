from datetime import date

import pytest

from app.policy import Customer, assess, days_ago

TODAY = date(2026, 6, 15)


def customer(billing="monthly", price=49.0, started=200, renewed=20, status="active"):
    return Customer("x", "X", "Professional", billing, price, days_ago(started, TODAY), days_ago(renewed, TODAY), status)


@pytest.mark.parametrize("age, allowed", [(0, True), (14, True), (15, False)])
def test_full_refund_window(age, allowed):
    result = assess(customer(started=age, renewed=age), "refund", TODAY)
    assert (result.within_policy, result.amount) == (allowed, 49.0 if allowed else 0.0)


def test_annual_renewal_is_refunded_for_the_unused_days():
    result = assess(customer("annual", 365.0, started=375, renewed=10), "refund", TODAY)
    assert (result.within_policy, result.amount) == (True, 355.0)


@pytest.mark.parametrize("renewed, allowed", [(30, True), (31, False)])
def test_annual_renewal_window(renewed, allowed):
    assert assess(customer("annual", 490.0, 400, renewed), "refund", TODAY).within_policy is allowed


def test_first_annual_term_is_not_a_renewal():
    assert assess(customer("annual", 490.0, 20, 20), "refund", TODAY).within_policy is False


def test_monthly_plan_has_no_renewal_refund():
    assert assess(customer(renewed=3), "refund", TODAY).within_policy is False


@pytest.mark.parametrize("action", ["close_account", "other"])
def test_judgement_calls_are_left_to_the_supervisor(action):
    assert assess(customer(), action, TODAY).within_policy is None


def test_inactive_account_is_flagged():
    assert assess(customer(status="cancelling"), "refund", TODAY).within_policy is None


def test_period_end_handles_short_months():
    c = Customer("x", "X", "Basic", "monthly", 19, date(2027, 1, 31), date(2027, 1, 31))
    assert c.period_ends == date(2027, 2, 28)
