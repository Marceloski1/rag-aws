import pytest

from rag.core.errors import ProviderError
from rag.core.models import ChatMessage
from rag.core.settings import Settings
from rag.providers.cloudflare.llm import CloudflareLLM

GEMMA = "@cf/google/gemma-4-26b-a4b-it"
LLAMA = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


class WorkersAIResponse:
    """The HTTP client boundary already unwraps Cloudflare's result object."""
    def __init__(self, result):
        self.result = result
        self.requests = []

    def request(self, method, path, body):
        self.requests.append((method, path, body))
        return self.result


@pytest.mark.parametrize("configured,expected", [(None, GEMMA), (LLAMA, LLAMA)])
def test_configured_model_selects_workers_ai_endpoint(monkeypatch, configured, expected):
    response = WorkersAIResponse({"response": "Test answer"})
    monkeypatch.setattr("rag.providers.cloudflare.llm.get_client", lambda settings, secrets: response)
    env = {} if configured is None else {"CF_LLM_MODEL": configured}
    provider = CloudflareLLM.from_settings(Settings.from_env(env), None)
    provider.generate([ChatMessage("user", "Question")])
    assert response.requests[0][1] == f"/ai/run/{expected}"


def test_gemma_uses_completion_token_budget_and_disables_thinking():
    response = WorkersAIResponse({"choices": [{"index": 0, "message": {"role": "assistant", "content": "Answer"}, "finish_reason": "stop"}]})
    CloudflareLLM(response, GEMMA).generate(
        [ChatMessage("system", "Use the context"), ChatMessage("user", "Question")],
        temperature=0.1, max_tokens=128,
    )
    method, _, body = response.requests[0]
    assert method == "POST"
    assert body == {
        "messages": [{"role": "system", "content": "Use the context"}, {"role": "user", "content": "Question"}],
        "temperature": 0.1,
        "max_completion_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_gemma_returns_only_final_content_and_preserves_usage():
    usage = {"prompt_tokens": 65, "completion_tokens": 8, "total_tokens": 73, "neurons": 0.80909085}
    response = WorkersAIResponse({
        "id": "example-completion", "object": "chat.completion", "created": 0, "model": GEMMA,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "GEMA-2026", "reasoning_content": "private-thought"}, "finish_reason": "stop"}],
        "usage": usage,
    })
    result = CloudflareLLM(response, GEMMA).generate([ChatMessage("user", "Question")])
    assert result.text == "GEMA-2026"
    assert result.usage == usage


def test_legacy_model_keeps_response_and_max_tokens_contract():
    response = WorkersAIResponse({"response": "Legacy answer", "usage": {"total_tokens": 10}})
    result = CloudflareLLM(response, LLAMA).generate([ChatMessage("user", "Question")], max_tokens=90)
    assert result.text == "Legacy answer"
    assert result.usage == {"total_tokens": 10}
    body = response.requests[0][2]
    assert body["max_tokens"] == 90
    assert "max_completion_tokens" not in body
    assert "chat_template_kwargs" not in body


@pytest.mark.parametrize("payload", [
    None, [], {}, {"choices": []}, {"choices": None}, {"choices": [None]},
    {"choices": [{"message": None}]},
    {"choices": [{"message": {"content": ""}}]},
    {"choices": [{"message": {"content": " \n "}}]},
    {"choices": [{"message": {"content": ["not plain text"]}}]},
    {"choices": [{"message": {"reasoning_content": "private-thought"}}]},
    {"response": ""}, {"response": {"reasoning_content": "private-thought"}},
])
def test_empty_or_malformed_completion_raises_sanitized_provider_error(payload):
    with pytest.raises(ProviderError) as error:
        CloudflareLLM(WorkersAIResponse(payload), GEMMA).generate([ChatMessage("user", "private-question")])
    assert "private-thought" not in str(error.value)
    assert "private-question" not in str(error.value)
