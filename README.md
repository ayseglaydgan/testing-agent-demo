# Testing LLM code with fakes

Unit tests for a small LLM classifier and a multi-step agent. They make no network calls, cost no tokens and give the same result on every run.

This is the demo code from my talk "Testing the Untestable: How to Test AI Applications and What About Cost?" at QEDx 2026, ING's Quality Engineering Day in Amsterdam. The banking examples are made up for the talk.

## Run the tests

You need Python 3 and two packages:

```bash
git clone https://github.com/ayseglaydgan/testing-agent-demo.git
cd testing-agent-demo
python3 -m venv .venv
source .venv/bin/activate
pip install llama-index-core pytest
pytest tests/ -v
```

You should see 7 passed and 2 deselected. The two deselected tests are the integration tests described below.

## The idea

The code under test never creates its own LLM. It receives one through the constructor, typed against LlamaIndex's `LLM` interface:

```python
classifier = ComplaintClassifier(llm=OpenAI(model="gpt-4o-mini"))          # production
classifier = ComplaintClassifier(llm=FixedResponseLLM(response="CARD_ISSUE"))  # test
```

The fakes extend LlamaIndex's own `CustomLLM` class, so the framework accepts them wherever it expects a model. A `MagicMock` doesn't work here: `ReActAgent` validates its `llm` argument and rejects it.

There are three fakes in `src/fake_llm.py`:

| Fake | What it returns | What you can test with it |
| --- | --- | --- |
| `FixedResponseLLM` | The same response every time | Your own logic around one LLM call |
| `EchoLLM` | The prompt it received | Whether the prompt was built correctly |
| `FakeLLMWithChain` | A scripted list of responses, one per call | A whole agent run |

## Testing an agent step by step

An agent calls the LLM several times in one run, and each response decides the next step. `FakeLLMWithChain` lets you script all of them:

```python
fake = FakeLLMWithChain(responses=[
    'Thought: classify the intent.\nAction: classify_intent\nAction Input: {"text": "I want a loan"}',
    'Thought: check eligibility.\nAction: check_eligibility\nAction Input: {"customer_id": "C-1001"}',
    'Thought: I have what I need.\nAnswer: You are eligible for a personal loan.',
])
agent = create_loan_agent(llm=fake)
```

The tests in `tests/test_loan_agent.py` then check that:

- the agent calls the right tools in the right order
- it stops calling tools and still answers when one of them returns an error
- each tool receives the arguments the LLM asked for

If the agent makes more calls than you scripted, the fake raises an `IndexError`, so an unexpected extra step fails the test.

LangChain's `FakeListLLM` and PydanticAI's `TestModel` are built on a similar idea.

## What these tests don't cover

They test your code around the model: prompts, parsing, tool calls and error handling. They say nothing about how good the model's answers are. For that you need evals against a real model.

## Files

| File | Contents |
| --- | --- |
| `src/classifier.py` | Sorts a customer complaint into one of four categories and falls back to `OTHER` |
| `src/loan_agent.py` | A ReAct agent with three stub tools |
| `src/fake_llm.py` | The three fakes |
| `src/main.py` | The same classifier with a real OpenAI model |
| `tests/test_classifier.py` | Four unit tests for the classifier |
| `tests/test_loan_agent.py` | Three tests that run the agent on scripted responses |
| `tests/test_rag_integration.py` | Two integration tests for RAG retrieval |

## Integration tests

These use a real embedding model with `EchoLLM` to check what a RAG pipeline retrieves. The first run downloads about 130 MB of model weights.

```bash
pip install -r requirements.txt
pytest tests/ -m integration -v
```

## Run it with a real model

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
python -m src.main
```
