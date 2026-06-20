"""
Production example — how ComplaintClassifier is wired up with a real OpenAI LLM.

This file is NOT executed during the conference demo. Its purpose is to make
the message visually concrete: the SAME classifier class accepts a fake LLM in
tests and a real LLM in production. The classifier itself doesn't change —
only the LLM passed into its constructor does. That is the payoff of
Dependency Injection.
"""

import os

# Concrete LlamaIndex LLM implementation used in production.
# This import never leaks into test code — tests only use fake_llm.
from llama_index.llms.openai import OpenAI


from src.classifier import ComplaintClassifier


def main() -> None:
    # Read the API key from an environment variable; never hard-code it.
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")

    # Construct the real LLM. In test code, this line is replaced by
    # `FixedResponseLLM(response="CARD_ISSUE")` — everything else is identical.
    llm = OpenAI(model="gpt-4o-mini", api_key=api_key)

    # Same classifier class, different LLM. This is the power of DI.
    classifier = ComplaintClassifier(llm=llm)

    sample_complaint = "My card got stuck in the ATM and I can't get it back."
    category = classifier.classify(sample_complaint)
    print(f"Complaint category: {category}")


if __name__ == "__main__":
    main()
