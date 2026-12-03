from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from nodes import support_nodes


TEMPLATE = "We identified your refund request for order #ORD-7842."


def make_state(**overrides):
    state = {
        "processed_message": "I want a refund for order #ORD-7842",
        "messages": [HumanMessage(content="I want a refund for order #ORD-7842")],
        "intent": "billing",
        "billing_issue": "refund_request",
        "order_id": "ORD-7842",
        "response": TEMPLATE,
    }
    state.update(overrides)
    return state


def mock_llm(content="Your refund for #ORD-7842 is under review."):
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content=content)
    return llm


def test_template_used_when_llm_responses_disabled():
    with patch.object(support_nodes.settings, "LLM_RESPONSES_ENABLED", False):
        result = support_nodes.finalize_response(make_state())

    assert result["response"] == TEMPLATE


def test_llm_writes_response_when_enabled():
    llm = mock_llm()

    with patch.object(support_nodes.settings, "LLM_RESPONSES_ENABLED", True), \
            patch("config.llm.get_llm", return_value=llm):
        result = support_nodes.finalize_response(make_state())

    assert result["response"] == "Your refund for #ORD-7842 is under review."
    assert result["messages"][0].content == result["response"]

    system_prompt = llm.invoke.call_args.args[0][0].content
    assert "order_id=ORD-7842" in system_prompt
    assert TEMPLATE in system_prompt


def test_human_reviewed_response_is_not_rewritten():
    llm = mock_llm()
    state = make_state(response="We locked your account.", human_reviewed=True)

    with patch.object(support_nodes.settings, "LLM_RESPONSES_ENABLED", True), \
            patch("config.llm.get_llm", return_value=llm):
        result = support_nodes.finalize_response(state)

    assert result["response"] == "We locked your account."
    llm.invoke.assert_not_called()


def test_falls_back_to_template_when_llm_fails():
    llm = MagicMock()
    llm.invoke.side_effect = RuntimeError("rate limited")

    with patch.object(support_nodes.settings, "LLM_RESPONSES_ENABLED", True), \
            patch("config.llm.get_llm", return_value=llm):
        result = support_nodes.finalize_response(make_state())

    assert result["response"] == TEMPLATE


def test_receive_query_resets_human_reviewed_flag():
    result = support_nodes.receive_query({"customer_message": "  hi  "})

    assert result["processed_message"] == "hi"
    assert result["human_reviewed"] is False
