"""
Unit tests for ComplaintClassifier.

Property to highlight on stage: no test makes a real HTTP call to OpenAI.
Each test injects its own LLM via the constructor. As a result, the suite is:
  - Fast (no network).
  - Deterministic (independent of the LLM's mood).
  - Free (no token spend).
  - Offline (no API key secret needed in CI).
"""

import pytest

from src.classifier import ComplaintClassifier
from src.fake_llm import EchoLLM, FixedResponseLLM


def test_classify_card_issue_returns_category():
    # Simulate the LLM returning "CARD_ISSUE".
    # FixedResponseLLM is a real CustomLLM — the classifier treats it
    # exactly like any other LLM and calls `complete` on it.
    fake_llm = FixedResponseLLM(response="CARD_ISSUE")
    classifier = ComplaintClassifier(llm=fake_llm)

    result = classifier.classify("My card is blocked, I can't unblock it.")

    # What we're testing: when the LLM returns a valid category, the
    # classifier passes it through as-is.
    assert result == "CARD_ISSUE"


def test_classify_invalid_category_falls_back_to_other():
    # LLMs sometimes return things outside our taxonomy. We're testing the
    # guardrail: "UNRELATED" isn't a valid category, so the classifier must
    # fall back to "OTHER".
    fake_llm = FixedResponseLLM(response="UNRELATED")
    classifier = ComplaintClassifier(llm=fake_llm)

    result = classifier.classify("Customer service kept me waiting too long.")

    # Confirms the whitelist guard is actually engaged.
    assert result == "OTHER"


def test_classify_empty_text_raises_value_error():
    # Empty input should be rejected BEFORE reaching the LLM. We don't
    # actually need a fake here — the LLM is never called — but the
    # constructor requires one, so we pass a throwaway fake.
    fake_llm = FixedResponseLLM(response="CARD_ISSUE")
    classifier = ComplaintClassifier(llm=fake_llm)

    # pytest.raises is the equivalent of JUnit's assertThrows / @Test(expected=...).
    with pytest.raises(ValueError):
        classifier.classify("   ")


def test_prompt_construction_is_correct():
    # EchoLLM records the prompt the classifier sends to it. That lets us
    # indirectly assert "is the prompt correctly constructed?" without
    # exposing the private _build_prompt method to tests.
    echo_llm = EchoLLM()
    classifier = ComplaintClassifier(llm=echo_llm)

    complaint = "My loan application was denied with no explanation."
    classifier.classify(complaint)

    sent_prompt = echo_llm.last_prompt

    # Properties we expect in the prompt — each one is a separate stage point:
    # 1) The complaint text is embedded verbatim.
    assert complaint in sent_prompt
    # 2) All four categories are listed in the prompt.
    assert "CARD_ISSUE" in sent_prompt
    assert "ACCOUNT_ISSUE" in sent_prompt
    assert "LOAN_ISSUE" in sent_prompt
    assert "OTHER" in sent_prompt
    # 3) The "return only the category name" instruction is present.
    assert "Return only the category name" in sent_prompt
