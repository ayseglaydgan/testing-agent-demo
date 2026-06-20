"""
Banking loan triage agent — the multi-step example used to demonstrate
trajectory mocking on stage.

Scenario: a customer asks about applying for a loan. The agent's job is to:
    1. classify the intent (loan-related?)
    2. check the customer's eligibility
    3. list the required documents
    4. respond with a final answer

Each of those is a separate LLM call. The point of this file is to provide
a real, working agent — same factory pattern as ComplaintClassifier — so
the trajectory mocking tests can run it end-to-end with a FakeLLMWithChain.

Tools below are stubs (deterministic returns). The point of the demo is the
AGENT ORCHESTRATION, not the tool internals. In production these would call
a real CRM, eligibility service, document catalogue.
"""

from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.tools import FunctionTool
from llama_index.core.llms import LLM


# --- Tools ----------------------------------------------------------------

def classify_intent(text: str) -> str:
    """Classify a customer message into one of the loan-related intents.

    Returns one of: LOAN_APPLICATION, LOAN_STATUS, LOAN_REPAYMENT, OTHER.
    """
    return "LOAN_APPLICATION"


def check_eligibility(customer_id: str) -> str:
    """Check whether the given customer is eligible for a loan.

    Returns a human-readable eligibility verdict.
    """
    # Stub behavior: certain customer IDs simulate a "not found" outcome.
    if customer_id == "C-9999":
        return "ERROR: customer not found in system"
    return f"Customer {customer_id} is eligible for a personal loan."


def list_required_docs(loan_type: str) -> str:
    """List the documents the customer must provide for the given loan type."""
    return (
        f"For a {loan_type} loan you need: pay stub, ID copy, proof of residence."
    )


# --- Agent factory --------------------------------------------------------

def create_loan_agent(llm: LLM) -> ReActAgent:
    """
    Build a loan triage agent wired with the three banking tools.

    Same DI principle as ComplaintClassifier: the LLM is INJECTED, not
    constructed inside. Tests pass a FakeLLMWithChain; production would
    pass a real provider like OpenAI(...).

    Note: there is no `tools` override parameter. Every test uses the
    same real tools — different agent behavior is driven entirely by the
    scripted LLM trajectory, not by tool substitution.
    """
    return ReActAgent(
        name="LoanTriageAgent",
        description=(
            "Triages customer loan inquiries: classifies the intent, "
            "checks eligibility, and lists required documents."
        ),
        tools=[
            FunctionTool.from_defaults(fn=classify_intent),
            FunctionTool.from_defaults(fn=check_eligibility),
            FunctionTool.from_defaults(fn=list_required_docs),
        ],
        llm=llm,
    )
