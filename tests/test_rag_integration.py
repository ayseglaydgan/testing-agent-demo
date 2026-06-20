"""
RAG pipeline integration tests — powered by EchoLLM.

The trick: EchoLLM returns whatever prompt it received. Inside a RAG pipeline,
that means the "response" exposes the FULL prompt the pipeline assembled —
retrieved context + prompt template + user query — so we can assert on each
piece without ever calling a real LLM.

Where this sits in the test pyramid:
  - Unit  (test_classifier.py):       classifier INTERNALS with a fake LLM, ms.
  - Integration (THIS FILE):          retrieval + prompt construction with
                                      a local embedding model + fake LLM,
                                      seconds. No network at runtime (the
                                      embedding model is downloaded once and
                                      cached).
  - E2E (not written):                real OpenAI end-to-end, minutes, $$$.

OPT-IN: `pytest tests/` skips this file (see pytest.ini).
Run it with: `pytest tests/ -m integration -v`

On first run, ~130MB of `BAAI/bge-small-en-v1.5` embedding weights are
downloaded. Subsequent runs hit the local cache.
"""

import pytest

from llama_index.core import VectorStoreIndex, Document

from src.fake_llm import EchoLLM


# Embedding model loaded once for the whole module — avoid the cost of
# reloading it per test. Small English-only model is plenty for these
# clearly-distinct banking FAQ documents.
#
# NOTE: the HuggingFaceEmbedding import is intentionally LAZY (inside the
# fixture, not at module top). Importing it pulls in torch, which is slow
# on first import. Keeping it out of module scope means pytest/VS Code can
# COLLECT this file instantly without triggering the torch import — the
# import only happens when an integration test actually runs.
@pytest.fixture(scope="module")
def embed_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")


# Banking FAQ documents — short, realistic, deliberately drawn from three
# different topics so retrieval has a clear "right answer" to find.
@pytest.fixture(scope="module")
def banking_index(embed_model):
    documents = [
        Document(text="Card password changes are made through the mobile app under 'My Cards > Change Password'."),
        Document(text="Account balance is synchronized once daily at midnight; intra-day transactions appear the next day."),
        Document(text="Required documents for a loan application: pay stub, ID copy, and proof of residence."),
    ]
    return VectorStoreIndex.from_documents(documents, embed_model=embed_model)


@pytest.mark.integration
def test_rag_retrieves_correct_chunk_and_places_in_prompt(banking_index):
    # EchoLLM — the heart of the pattern: the query engine's prompt to the
    # LLM comes back to us as the "response".
    echo = EchoLLM()
    # similarity_top_k=1 forces a single chunk, making assertions deterministic.
    query_engine = banking_index.as_query_engine(llm=echo, similarity_top_k=1)

    # Query phrased so retrieval has to find the card-password document
    # (lexical overlap is enough; semantic similarity makes it stronger).
    response = query_engine.query("How do I change my card password?")

    # `response` is actually the FULL prompt that reached the LLM — EchoLLM
    # returned it; the query engine presented it as the response. No debug
    # logging needed; the test makes the prompt observable.
    sent_prompt = str(response)

    # 1) Was the CORRECT chunk retrieved? — positive assertion.
    assert "mobile app" in sent_prompt
    assert "Change Password" in sent_prompt

    # 2) Did UNRELATED chunks leak into the prompt? — negative assertion;
    #    proves the top_k retrieval is doing its job.
    assert "Account balance" not in sent_prompt
    assert "pay stub" not in sent_prompt

    # 3) Is the user's question preserved in the prompt? — proves the
    #    query_str slot in the template was filled correctly.
    assert "How do I change my card password" in sent_prompt

    # 4) Is LlamaIndex's default RAG template skeleton present?
    #    Early warning if a framework upgrade changes the template
    #    (a classic source of "what broke after the vendor lib bump?" pain).
    assert "Context information" in sent_prompt


@pytest.mark.integration
def test_rag_does_not_select_wrong_chunk_for_unrelated_query(banking_index):
    # Negative retrieval test: an unrelated query must NOT pull in the
    # other documents.
    echo = EchoLLM()
    query_engine = banking_index.as_query_engine(llm=echo, similarity_top_k=1)

    response = query_engine.query("What documents do I need to bring for a loan?")
    sent_prompt = str(response)

    # Correct chunk: the loan-documents one.
    assert "pay stub" in sent_prompt

    # Wrong chunks must NOT appear.
    assert "Card password" not in sent_prompt
    assert "Account balance" not in sent_prompt
