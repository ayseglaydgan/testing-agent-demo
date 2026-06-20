"""
ComplaintClassifier — a banking customer complaint classifier.

This is the "production code" side of the testing pattern presented on stage.
The key property: the class does NOT depend directly on OpenAI (or any other
concrete LLM). It speaks only to LlamaIndex's `LLM` interface, which lets us
inject a type-compatible Fake LLM at test time — zero network, zero token cost,
fully deterministic behavior.
"""

# LlamaIndex's LLM contract (interface). Think of it like a Java interface —
# concrete implementations (OpenAI, Anthropic, Ollama, ...) all satisfy it.
# We type the constructor parameter against the interface, not against any
# concrete provider. That's Dependency Inversion in its purest form.
from llama_index.core.llms import LLM


# The single source of truth for the categories accepted in our taxonomy.
# If the LLM ever returns anything else, the classifier falls back to "OTHER".
VALID_CATEGORIES = {"CARD_ISSUE", "ACCOUNT_ISSUE", "LOAN_ISSUE", "OTHER"}


class ComplaintClassifier:
    """
    Classifies a customer complaint into a fixed taxonomy.

    DI note — familiar to anyone with a Java/Spring background:
    instead of constructing its own LLM (`new OpenAI()`), the classifier
    receives one through its constructor. This is the same idea as Spring's
    `@Autowired` constructor injection. The benefit: at test time we hand it
    a Fake LLM; in production we hand it a real OpenAI client. The class
    itself never knows the difference — it only sees "something that
    satisfies the LLM contract".
    """

    # Constructor takes an LLM. The type hint is `LLM` — i.e. LlamaIndex's
    # base interface. Which concrete implementation arrives is none of our
    # business.
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def classify(self, complaint_text: str) -> str:
        # Empty-input validation — cheap guard, executed before we spend a
        # single LLM call. This is the check covered by the "no fake even
        # needed" test in the suite.
        if complaint_text is None or complaint_text.strip() == "":
            raise ValueError("Complaint text cannot be empty.")

        # Prompt construction is extracted into its own method. This both
        # improves readability and gives us a single point to assert on when
        # we want to test what the LLM actually receives (see EchoLLM tests).
        prompt = self._build_prompt(complaint_text)

        # The single LLM call — the heart of the pattern. `complete` is
        # LlamaIndex's synchronous completion method; it returns a
        # CompletionResponse from which we read `.text`.
        response = self._llm.complete(prompt)

        # Response parsing: LLMs often pad with whitespace, newlines, or
        # casing differences. Normalize before comparing.
        category = response.text.strip().upper()

        # Whitelist guard: because LLMs return free-form text, anything
        # outside our taxonomy is coerced to the safe default ("OTHER").
        # In production systems this is what's known as a guardrail.
        if category not in VALID_CATEGORIES:
            return "OTHER"
        return category

    # Centralizing prompt construction makes the prompt itself test-friendly
    # (see test_prompt_construction_is_correct) and gives us one place to
    # change wording later.
    def _build_prompt(self, complaint_text: str) -> str:
        return (
            "Classify the following customer complaint into EXACTLY ONE of "
            "these categories: CARD_ISSUE, ACCOUNT_ISSUE, LOAN_ISSUE, OTHER.\n"
            "Return only the category name, nothing else.\n\n"
            f"Complaint: {complaint_text}"
        )
