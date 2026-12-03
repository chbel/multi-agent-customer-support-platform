import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import settings
from graph.state import SupportState


logger = logging.getLogger(__name__)


RESPONSE_SYSTEM_PROMPT = """You are a friendly, professional customer support agent.
Write the reply the customer will read.

Rules:
- Answer the customer's latest message directly and helpfully, in the customer's language.
- Use the workflow outcome below as the facts about their case (issue type, order or
  reference numbers, diagnosis). Never invent account data, refunds, amounts or actions
  that the outcome does not state.
- If the workflow outcome does not fit the latest message (for example a greeting or a
  vague message), ignore it and respond naturally, asking what they need help with.
- Give concrete next steps when useful. Keep it concise: at most 6 short sentences or a
  short list. No markdown headings.

Workflow outcome:
intent: {intent}
issue: {issue}
references: {references}
diagnostic result: {diagnostic}
template reply: {template}"""


def receive_query(state: SupportState) -> dict:
    customer_message = state["customer_message"].strip()

    return {
        "processed_message": customer_message,
        "human_reviewed": False,
        "messages": [
            HumanMessage(content=customer_message)
        ],
    }


def generate_llm_response(state: SupportState, template: str) -> str:
    # Imported lazily so the module does not require LLM settings at import time.
    from config.llm import get_llm

    issue = (
        state.get("billing_issue")
        or state.get("technical_issue")
        or state.get("account_issue")
        or state.get("general_issue")
        or "unknown"
    )
    references = ", ".join(
        f"{key}={state[key]}"
        for key in ("order_id", "reference_id", "return_id")
        if state.get(key)
    ) or "none"

    system = RESPONSE_SYSTEM_PROMPT.format(
        intent=state.get("intent", "unknown"),
        issue=issue,
        references=references,
        diagnostic=state.get("diagnostic_result") or "none",
        template=template,
    )

    # Recent conversation (already includes the latest customer message).
    history = list(state.get("messages", []))[-8:]

    result = get_llm().invoke([SystemMessage(content=system), *history])
    content = result.content if isinstance(result.content, str) else ""

    return content.strip() or template


def finalize_response(state: SupportState) -> dict:
    response = state["response"]

    # Human-written replies are delivered exactly as written.
    if settings.LLM_RESPONSES_ENABLED and not state.get("human_reviewed"):
        try:
            response = generate_llm_response(state, response)
        except Exception as exc:  # fall back to the deterministic reply
            logger.warning(
                "LLM response generation failed; using template reply. error=%s",
                exc,
            )

    return {
        "response": response,
        "messages": [
            AIMessage(content=response)
        ],
    }
