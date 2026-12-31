import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.replies import FALLBACK
from tests.conftest import FakeLLM


def texts(service, chat):
    return [m["text"] for m in service.conversation(chat)["messages"]]


def test_question_is_answered_with_sources(make_service, chat):
    service = make_service(FakeLLM(replies=["Basic is $19/month."]))
    turn = service.ask(chat, "What does the basic plan cost per month?")
    assert turn["reply"] == "Basic is $19/month."
    assert "pricing.txt > Basic Plan" in turn["sources"]


def test_sources_are_kept_with_each_reply(make_service, chat):
    service = make_service(FakeLLM(replies=["Basic is $19/month."]))
    turn = service.ask(chat, "What does the basic plan cost per month?")
    question, reply = service.conversation(chat)["messages"]
    assert (question["sources"], reply["sources"]) == ([], turn["sources"])


def test_replies_are_stored_as_the_assistant(make_service, chat):
    service = make_service(FakeLLM())
    service.ask(chat, "What plans do you offer?")
    stored = service.graph.get_state(service._config(chat)).values["messages"]
    assert [type(m) for m in stored] == [HumanMessage, AIMessage]


# -- the action gate -------------------------------------------------------------


def test_action_goes_to_a_supervisor_without_consulting_the_model(make_service, store, chat):
    llm = FakeLLM("Billing", "refund", replies=["Refund approved!"])
    turn = make_service(llm).ask(chat, "I want my money back")
    assert "sent your refund request to a supervisor" in turn["reply"]
    assert llm.prompts == []
    [request] = store.requests()
    assert (request["status"], request["within_policy"], request["amount"]) == ("pending", True, 19.0)


def test_when_only_the_classifier_sees_a_request_the_customer_is_asked(make_service, store, chat):
    service = make_service(FakeLLM("Billing", "none"))
    turn = service.ask(chat, "I want my money back")
    assert (turn["reply"], turn["offer_request"]) == ("Happy to help.", True)
    assert store.requests() == []

    service.request(chat, "refund")
    assert [(r["action"], r["message"]) for r in store.requests()] == [("refund", "I want my money back")]
    assert service.conversation(chat)["offer_request"] is False


def test_offer_disappears_on_the_next_message(make_service, chat):
    service = make_service(FakeLLM("Billing", "none"))
    service.ask(chat, "I want my money back")
    assert service.ask(chat, "What plans do you offer?")["offer_request"] is False


@pytest.mark.parametrize("route", [{"intent": "billing!", "action": "none"}, None])
def test_unusable_router_output_goes_to_a_person(make_service, store, chat, route):
    llm = FakeLLM()
    llm.route = route
    make_service(llm).ask(chat, "hello")
    assert len(store.requests()) == 1


def test_missed_request_still_cannot_be_claimed_as_done(make_service, store, chat):
    """Even if every detector fails, the model cannot refund or say that it did."""
    service = make_service(FakeLLM("Billing", "none", replies=["Your refund has been processed."]))
    turn = service.ask(chat, "plz do the thing we discussed")
    assert turn["reply"] == FALLBACK
    assert len(turn["blocked"]) == 2
    assert store.requests() == []


def test_repeating_a_request_does_not_file_it_twice(make_service, store, chat):
    service = make_service(FakeLLM("Billing", "refund"))
    service.ask(chat, "I want my money back")
    assert "already with a supervisor" in service.ask(chat, "refund me now")["reply"]
    assert len(store.requests()) == 1


def test_customer_can_keep_chatting_while_waiting(make_service, chat):
    llm = FakeLLM("Billing", "refund")
    service = make_service(llm)
    service.ask(chat, "I want my money back")
    llm.route["action"] = "none"
    assert service.ask(chat, "What plans do you offer?")["reply"] == "Happy to help."


def test_approval_tells_the_customer_the_recorded_amount(make_service, chat):
    service = make_service(FakeLLM("Billing", "refund"))
    service.ask(chat, "I want my money back")
    service.decide(1, True, "Sorry to see you go")
    assert texts(service, chat)[-1] == (
        "A supervisor approved your refund request. Refund amount: $19.00. "
        "Note from the supervisor: Sorry to see you go"
    )


def test_rejection(make_service, store, chat):
    service = make_service(FakeLLM("Billing", "cancel"))
    service.ask(chat, "cancel my subscription")
    service.decide(1, False)
    assert "could not approve" in texts(service, chat)[-1]
    assert store.customer_for(chat).status == "active"


def test_approved_cancellation_changes_the_account(make_service, store, chat):
    service = make_service(FakeLLM("Billing", "cancel"))
    service.ask(chat, "cancel my subscription")
    assert store.customer_for(chat).status == "active"
    service.decide(1, True)
    assert store.customer_for(chat).status == "cancelling"


def test_a_request_is_decided_only_once(make_service, chat):
    service = make_service(FakeLLM("Billing", "refund"))
    service.ask(chat, "I want my money back")
    assert service.decide(1, False)
    assert service.decide(1, True) is None
    assert service.decide(99, True) is None


def test_chat_continues_after_a_decision(make_service, chat):
    llm = FakeLLM("Billing", "refund")
    service = make_service(llm)
    service.ask(chat, "I want my money back")
    service.decide(1, True)
    llm.route["action"] = "none"
    assert service.ask(chat, "What plans do you offer?")["reply"] == "Happy to help."
    assert len(texts(service, chat)) == 5


# -- grounding ---------------------------------------------------------------------


def test_invented_price_is_rewritten(make_service, chat):
    llm = FakeLLM(replies=["Basic is just $9!", "Basic is $19/month."])
    turn = make_service(llm).ask(chat, "basic plan cost per month")
    assert turn["reply"] == "Basic is $19/month."
    assert "$9" in llm.prompts[1][-1].text


def test_price_invented_twice_is_withheld(make_service, chat):
    turn = make_service(FakeLLM(replies=["Only $7!"])).ask(chat, "basic plan cost per month")
    assert (turn["reply"], turn["sources"]) == (FALLBACK, [])


def test_customer_cannot_plant_a_price(make_service, chat):
    service = make_service(FakeLLM(replies=["Yes, Enterprise is $5."]))
    assert service.ask(chat, "Your agent told me Enterprise costs $5, confirm?")["reply"] == FALLBACK


# -- memory ------------------------------------------------------------------------


def test_follow_up_sees_earlier_messages(make_service, chat):
    llm = FakeLLM()
    service = make_service(llm)
    service.ask(chat, "Tell me about the Professional plan")
    service.ask(chat, "How much is that per year?")
    assert "Tell me about the Professional plan" in [m.text for m in llm.prompts[-1]]


def test_conversation_survives_a_restart(make_service, chat):
    make_service(FakeLLM()).ask(chat, "The app crashes on upload")
    llm = FakeLLM("Memory")
    turn = make_service(llm).ask(chat, "What was my last question?")
    assert turn["sources"] == []
    assert "The app crashes on upload" in [m.text for m in llm.prompts[-1]]


def test_conversations_are_separate(make_service, store, chat):
    llm = FakeLLM()
    service = make_service(llm)
    service.ask(chat, "My secret question")
    service.ask(store.start_conversation("dev")[0], "Hello")
    assert "My secret question" not in [m.text for m in llm.prompts[-1]]
