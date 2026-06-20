"""
Fake LLM implementations used in tests.

KEY DISTINCTION (called out on stage) — Mock vs. Fake:

- Mock (e.g. unittest.mock.MagicMock): a stand-in object on which any
  attribute or method can be called, recording how it was used. It is NOT
  type-compatible — if you hand it to LlamaIndex's agent layer, the
  framework may reject it ("this isn't an LLM"). You assert against
  recorded interactions. Very flexible, but provides no guarantee that
  your code works with anything that actually satisfies the LLM contract.

- Fake (this file): a real Python class. It genuinely extends LlamaIndex's
  `CustomLLM` base. From the type system's point of view it IS an LLM;
  only its behavior is simplified for testing (e.g. always return the
  same response). What you gain: when your tests pass, you know your
  code interoperates with something that fulfills the same contract a
  real provider would.

Industry consensus (Vargas / CallSphere 2026 / Laszlo Sragner):
Fakes are preferred for unit-testing LLM-driven code. Mocks can be
misleading when testing prompt construction or agent orchestration.
"""

from typing import Any

# CustomLLM — LlamaIndex's "write your own LLM" base class.
# Python's ABC (Abstract Base Class) and abstract method concept maps
# directly onto Java's `abstract class`: subclasses MUST implement certain
# methods or the class can't be instantiated. Think of it as the
# Spring Boot pattern of writing `abstract class BaseService` with a
# `protected abstract void handle()` that concrete services fill in.
from llama_index.core.llms import (
    CustomLLM,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)

# @llm_completion_callback() — required decorator so LlamaIndex's
# observability / callback infrastructure can hook into `complete` calls.
# Compare it to Spring's @Transactional: it doesn't change functional
# behavior, it wraps framework hooks around the method. If you're writing
# a custom LLM, applying this decorator is part of the contract.
from llama_index.core.llms.callbacks import llm_completion_callback


# EchoLLM — LLM'e gönderilen promptu kaydeden ve yanıt olarak aynı metni döndüren basit bir sahte LLM. Özellikle RAG sınıflandırıcısının LLM'e gönderdiği promptun içeriğini test etmek için kullanılır. Testler, `last_prompt` alanını kontrol ederek sınıflandırıcının doğru promptu oluşturduğunu doğrulayabilir.
class EchoLLM(CustomLLM):
    """
    The simplest fake: returns the prompt back as the response.

    Purpose: test the content of the prompt the classifier sends to the LLM.
    After a call, the prompt can be read off the `last_prompt` field.
    """

    # Pydantic field — CustomLLM is a Pydantic model, so Pydantic generates
    # the constructor and performs type validation; that's why `EchoLLM()`
    # works with no arguments. `last_prompt` isn't passed at construction
    # time; it's a field updated during tests.
    last_prompt: str = ""
    # Could we have written a manual __init__ instead? No — CustomLLM
    # already has a constructor (from Pydantic) that we don't want to
    # override. Pydantic's auto-generated constructor is exactly what we
    # need here.

    @property
    def metadata(self) -> LLMMetadata:
        # The framework asks for context window / model name in some code
        # paths. We supply dummy values — we're not a real model, we're a
        # test fake.
        return LLMMetadata(
            context_window=4096,
            num_output=512,
            model_name="echo-fake",
        )

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        # Record the prompt so the test can inspect it.
        self.last_prompt = prompt
        # And echo the prompt back as the "response".
        return CompletionResponse(text=prompt)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        # CustomLLM declares this method abstract; we must implement it
        # even if we never use it (the contract demands it). The minimal
        # form: a generator that yields a single chunk.
        def gen():
            yield CompletionResponse(text=prompt, delta=prompt)
        return gen()


#Aynı LLM objesini kullanarak LLM bağlantısının aynısını simüle ediyor ancak her zaman sabit bir yanıt döndürüyor. Bu, testler için deterministik bir ortam sağlar.
class FixedResponseLLM(CustomLLM):
    """
    A configurable fake: returns a fixed string given at construction time.

    This is the fake you'll reach for most often. When testing the
    classifier, the question we want to answer is "if the LLM returns X,
    does my code behave correctly?". By fixing the LLM response, the test
    becomes deterministic — which solves the core difficulty of testing
    LLM-driven code.
    """

    # Pydantic field: supplied at construction time as
    # `FixedResponseLLM(response="CARD_ISSUE")`.
    response: str

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=4096,
            num_output=512,
            model_name="fixed-fake",
        )

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        # Ignore the prompt entirely; return the configured response.
        return CompletionResponse(text=self.response)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        # Again, required by the abstract contract — minimal implementation.
        def gen():
            yield CompletionResponse(text=self.response, delta=self.response)
        return gen()

# Bir agent'in birden fazla LLM çağrısı yaptığı durumlar için tasarlanmış gelişmiş bir sahte LLM. Yapay zeka ajanları, tek bir çalıştırmada N ardışık LLM çağrısı yapabilir — her çağrının yanıtı, ajanın sonraki kararını (hangi aracı kullanacağı, hangi argümanlarla, ne zaman duracağı) yönlendirir. Agent davranışını deterministik olarak test etmek için, tüm N yanıtı sırayla önceden tanımlamamız gerekir. FakeLLMWithChain, bu "trajektori taklidi"ni mümkün kılar: ajanın tam karar zincirini önceden tanımlayın, ajanı çalıştırın, zinciri doğru şekilde takip ettiğini doğrulayın.
class FakeLLMWithChain(CustomLLM):
    """
    A fake LLM that returns a CHAIN of pre-scripted responses, one per call,
    in order. The foundation of "trajectory mocking" for multi-step agents.

    Why this exists:
        FixedResponseLLM returns the same response forever. That's fine for
        single-call code. But an AGENT makes N sequential LLM calls in one
        run — each call's response steers the agent's next decision (which
        tool to invoke, with what args, when to stop). To test agent
        behavior deterministically, we need to script ALL N responses in
        order. That's trajectory mocking: pre-define the LLM's full
        decision chain, run the agent, assert it followed the chain
        correctly.

    Industry precedent: LangChain's FakeListLLM, PydanticAI's TestModel.
    The pattern is established; this class is its LlamaIndex equivalent.
    """

    # The list of scripted responses, supplied at construction time:
    # FakeLLMWithChain(responses=["resp1", "resp2", ...]).
    responses: list[str]

    # Mutable Pydantic field tracking how many responses have been consumed.
    # Public so tests can assert "agent made exactly N calls" by checking
    # call_index after the run.
    call_index: int = 0

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=4096,
            num_output=512,
            model_name="fake-with-chain",
        )

    @llm_completion_callback()
    def complete(self, prompt: str, **kwargs: Any) -> CompletionResponse:
        # Loudly fail if the agent calls us more times than scripted.
        # Silent fallbacks hide trajectory-length bugs; better to surface
        # them as a clear IndexError in the test output.
        if self.call_index >= len(self.responses):
            raise IndexError(
                f"FakeLLMWithChain exhausted: agent made call #{self.call_index + 1} "
                f"but only {len(self.responses)} responses were scripted."
            )
        response_text = self.responses[self.call_index]
        self.call_index += 1
        return CompletionResponse(text=response_text)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, **kwargs: Any) -> CompletionResponseGen:
        # Required by CustomLLM's abstract contract. Mirrors complete():
        # advance the index, yield one chunk.
        if self.call_index >= len(self.responses):
            raise IndexError(
                f"FakeLLMWithChain exhausted: agent made call #{self.call_index + 1} "
                f"but only {len(self.responses)} responses were scripted."
            )
        response_text = self.responses[self.call_index]
        self.call_index += 1

        def gen():
            yield CompletionResponse(text=response_text, delta=response_text)
        return gen()
