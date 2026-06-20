# Complaint Classifier — LLM Testing Pattern Demo

> Conference demo code — **Quality Engineering Day (internal), Amsterdam, 2026-07-01**.
> This repo is the simplest possible version of the on-stage pattern:
> unit-testing LLM-driven code with hand-written Fake LLMs.

---

## What this project is

A banking complaint classifier (`ComplaintClassifier`) built on the LlamaIndex
LLM interface, plus the test scaffolding that lets us:

1. Run **the same classifier** with a real OpenAI client in production, and
2. Run it with a hand-written Fake LLM in tests.

Zero code change to the classifier between the two. The pattern boils down to:
**Dependency Injection + a Fake (not a Mock) + extending the framework's
own LLM base class.**

---

## Why this pattern?

There is an industry-wide convergence on this approach:

| Source                        | Takeaway                                                                                                |
| ----------------------------- | ------------------------------------------------------------------------------------------------------- |
| Vargas (AI Enhanced Engineer) | "Use fakes, not mocks — agent infrastructure expects type compatibility."                               |
| CallSphere 2026               | Over 80% of production LLM-pipeline tests are written against fake LLMs.                                |
| MLOps Community 2025          | For deterministic tests, inject the LLM through the constructor; never `new` it inside.                 |
| Laszlo Sragner                | The Echo + Configurable Fake duo cleanly separates prompt-construction tests from business-logic tests. |

**MagicMock** can imitate the `CompletionResponse` shape, but LlamaIndex's agent
and callback layers don't recognize it as an actual LLM. A **Fake** that
genuinely extends `CustomLLM` is type-compatible, so the same tests scale up
to agent scenarios.

---

## The banking scenario

A free-form customer complaint is classified into one of four categories:

- `CARD_ISSUE` — blocked cards, ATM retention, lost/stolen cards
- `ACCOUNT_ISSUE` — balance, IBAN, account operations
- `LOAN_ISSUE` — applications, instalments, interest
- `OTHER` — everything else (also where the classifier falls back if the LLM
  returns anything outside the taxonomy)

This isn't a literal ING workflow, but it's a plausible one — pre-classification
of help-desk traffic is common in banking.

---

## Setup

```bash
# Virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Minimal dependencies
pip install -r requirements.txt

# Run unit tests (NO real OpenAI calls, NO network)
pytest tests/ -v
```

Expected output:

```
tests/test_classifier.py::test_classify_card_issue_returns_category PASSED
tests/test_classifier.py::test_classify_invalid_category_falls_back_to_other PASSED
tests/test_classifier.py::test_classify_empty_text_raises_value_error PASSED
tests/test_classifier.py::test_prompt_construction_is_correct PASSED
tests/test_loan_agent.py::test_happy_path_trajectory_executes_all_tools_in_order PASSED
tests/test_loan_agent.py::test_error_recovery_when_tool_fails_agent_gracefully_responds PASSED
tests/test_loan_agent.py::test_tool_receives_arguments_scripted_in_the_chain PASSED

======================= 7 passed, 2 deselected ==========================
```

The 2 "deselected" tests are opt-in integration tests — see below.

### Integration tests (opt-in)

`tests/test_rag_integration.py` uses EchoLLM to test a RAG pipeline's
retrieval behavior. Skipped by default because it downloads ~130 MB of
embedding model weights on first run. To run:

```bash
pytest tests/ -m integration -v
```

Expected: 2 passed (~45 s on first run, ~5 s once cached).

### Production example

Optional — not needed for the demo:

```bash
export OPENAI_API_KEY=sk-...
python -m src.main
```

---

## What each file demonstrates on stage

| File                            | Used to make this point                                                              |
| ------------------------------- | ------------------------------------------------------------------------------------ |
| `src/classifier.py`             | "No OpenAI anywhere — only the `LLM` interface."                                     |
| `src/fake_llm.py`               | "Fake vs. Mock" distinction + why we extend `CustomLLM`.                             |
| `tests/test_classifier.py`      | "Four tests, zero network, fully deterministic."                                     |
| `src/main.py`                   | "Same classifier — only the constructor argument changed."                           |
| `src/loan_agent.py`             | "Same DI principle scaled up to a multi-step agent."                                 |
| `tests/test_loan_agent.py`      | **Headline pattern.** Trajectory mocking — scripting an agent's full decision chain. |
| `tests/test_rag_integration.py` | (For Q&A) "The same EchoLLM pattern tests RAG retrieval."                            |

---

## Trajectory Mocking — The Headline Pattern

`FixedResponseLLM` and `EchoLLM` solve the **single-call** case. Real agents
make N sequential LLM calls in one run — each call's response steers the
next decision (which tool to invoke, with what args, when to stop). To test
agent behavior deterministically, every response in the chain must be
controllable.

That's what `FakeLLMWithChain` is for: it takes a `list[str]` of responses
at construction time and returns them in order, one per call.

```python
fake = FakeLLMWithChain(responses=[
    "Thought: classify the intent.\nAction: classify_intent\nAction Input: {...}",
    "Thought: check eligibility.\nAction: check_eligibility\nAction Input: {...}",
    "Thought: list the documents.\nAction: list_required_docs\nAction Input: {...}",
    "Thought: I have everything I need.\nAnswer: You are eligible...",
])
agent = create_loan_agent(llm=fake)
```

The agent thinks it's reasoning. Actually we scripted every step.
**Zero LLM cost, full coverage of tool selection, parameter passing, and
error recovery.** That's trajectory mocking.

The three tests in `tests/test_loan_agent.py` cover:

| Test                                                            | What it proves                                                                                                               |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `test_happy_path_trajectory_executes_all_tools_in_order`        | Agent walks the full 4-step chain, calls all 3 tools in order                                                                |
| `test_error_recovery_when_tool_fails_agent_gracefully_responds` | When a tool returns "ERROR", the agent stops calling tools and produces a graceful response (the docs tool is never reached) |
| `test_tool_receives_arguments_scripted_in_the_chain`            | The tool receives the exact arguments the LLM's `Action Input` JSON specified — i.e. the LLM→tool argument bridge works      |

Prior art for this pattern: LangChain's `FakeListLLM`, PydanticAI's
`TestModel`. The pattern is established; this is its LlamaIndex equivalent.

---
