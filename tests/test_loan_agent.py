"""
Trajectory mocking tests for the loan triage agent.

THE HEADLINE PATTERN of the conference talk lives here. The same DI +
type-compatible-Fake principle from test_classifier.py now scales to a
MULTI-STEP agent: instead of one scripted response, we script the WHOLE
chain of N responses the agent will receive — one per LLM call. The
agent runs, makes its tool choices based on those scripted responses, and
we assert that the resulting trajectory (which tools, in what order, with
what args, with what final answer) is what we wanted.

Zero network. Zero token cost. Fully deterministic.
"""

import asyncio

from llama_index.core.agent.workflow import ToolCall

from src.fake_llm import FakeLLMWithChain
from src.loan_agent import create_loan_agent


def _run(agent, user_msg: str):
    """Helper: run the async ReActAgent from a sync test and capture every
    ToolCall event emitted by the agent's workflow.

    Returns (final_result, tool_calls) where tool_calls is an ordered list
    of (tool_name, tool_kwargs) tuples — one per tool the agent invoked.
    """
    async def runner():
        handler = agent.run(user_msg=user_msg)
        tool_calls: list[tuple[str, dict]] = []
        async for event in handler.stream_events():
            if isinstance(event, ToolCall):
                tool_calls.append((event.tool_name, event.tool_kwargs))
        result = await handler
        return result, tool_calls

    return asyncio.run(runner())


def test_happy_path_trajectory_executes_all_tools_in_order():
    # Four scripted LLM responses — one per "decision point" in the agent loop:
    #   1) decide to classify the intent
    #   2) decide to check eligibility
    #   3) decide to list required docs
    #   4) deliver the final answer
    # Each response follows LlamaIndex's ReAct format (Thought / Action /
    # Action Input — or Thought / Answer for the final response).
    scripted_chain = [
        (
            "Thought: The user wants to apply for a loan. I'll classify the intent first.\n"
            'Action: classify_intent\n'
            'Action Input: {"text": "I want to apply for a personal loan"}'
        ),
        (
            "Thought: The intent is LOAN_APPLICATION. Now I'll check the customer's eligibility.\n"
            'Action: check_eligibility\n'
            'Action Input: {"customer_id": "C-1001"}'
        ),
        (
            "Thought: The customer is eligible. Now I'll list the required documents.\n"
            'Action: list_required_docs\n'
            'Action Input: {"loan_type": "personal"}'
        ),
        (
            "Thought: I have everything I need to respond to the customer.\n"
            "Answer: You are eligible for a personal loan. You'll need a pay stub, "
            "an ID copy, and proof of residence."
        ),
    ]

    fake = FakeLLMWithChain(responses=scripted_chain)

    agent = create_loan_agent(llm=fake)

    result, tool_calls = _run(agent, "I want to apply for a personal loan")

    # ordered list of tool names. Order-sensitive: any wrong tool, missing
    # tool, or extra tool fails this line.
    called_tools = [name for name, _ in tool_calls]
    assert called_tools == ["classify_intent", "check_eligibility", "list_required_docs"]

    # "what the LLM said" and "what the tool received".
    assert tool_calls[0] == ("classify_intent",    {"text": "I want to apply for a personal loan"})
    assert tool_calls[1] == ("check_eligibility",  {"customer_id": "C-1001"})
    assert tool_calls[2] == ("list_required_docs", {"loan_type": "personal"})

    # no extra calls.
    assert fake.call_index == 4

    result_text = str(result).lower()
    assert "eligible" in result_text
    assert "pay stub" in result_text


def test_error_recovery_when_tool_fails_agent_gracefully_responds():

    scripted_chain = [
        (
            "Thought: Classify the loan-related intent.\n"
            'Action: classify_intent\n'
            'Action Input: {"text": "I want a loan"}'
        ),
        (
            "Thought: Check the customer's eligibility.\n"
            'Action: check_eligibility\n'
            'Action Input: {"customer_id": "C-9999"}'
        ),
        (
            "Thought: The eligibility check failed; I cannot verify the customer. "
            "I will not proceed with listing documents. I should apologize and "
            "direct the user to a human representative.\n"
            "Answer: I'm sorry, I couldn't verify your customer details. "
            "Please contact a representative for further assistance."
        ),
    ]

    fake = FakeLLMWithChain(responses=scripted_chain)
    agent = create_loan_agent(llm=fake)  

    result, tool_calls = _run(agent, "I want a loan")

    # Trajectory length: exactly 3 LLM calls (not 4). The agent did NOT
    # make a fourth call after the failure — it short-circuited to the
    # final answer instead.
    assert fake.call_index == 3

    # The docs tool was NEVER called. This is the recovery assertion:
   
    called_tools = [name for name, _ in tool_calls]
    assert "list_required_docs" not in called_tools

    # Only the two tools BEFORE the failure point ran.
    assert called_tools == ["classify_intent", "check_eligibility"]

    # The final response reflects the apology/escalation path.
    result_text = str(result).lower()
    assert "representative" in result_text or "sorry" in result_text


def test_tool_receives_arguments_scripted_in_the_chain():
    scripted_chain = [
        (
            "Thought: Classify the user's request.\n"
            'Action: classify_intent\n'
            'Action Input: {"text": "I want a 50000 EUR personal loan for home renovation"}'
        ),
        (
            "Thought: I have the classification. I will respond directly.\n"
            "Answer: Thank you, your inquiry has been logged."
        ),
    ]

    fake = FakeLLMWithChain(responses=scripted_chain)
    agent = create_loan_agent(llm=fake)

    _result, tool_calls = _run(agent, "I want a loan")

    assert tool_calls == [
        ("classify_intent", {"text": "I want a 50000 EUR personal loan for home renovation"}),
    ]
