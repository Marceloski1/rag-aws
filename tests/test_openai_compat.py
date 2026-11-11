import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest
from rag.core import registry
from rag.core.errors import ProviderError
from rag.core.models import ChatMessage
from rag.core.settings import Settings
from rag.providers.openai_compat import OpenAICompatEmbeddings, OpenAICompatLLM


def _make_mock_response(data: dict):
    body = json.dumps(data).encode("utf-8")
    mock_resp = MagicMock()
    mock_resp.read.return_value = body
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = None
    return mock_resp


def test_openai_compat_embeddings_from_settings():
    settings = Settings.from_env({
        "OPENAI_BASE_URL": "http://my-host:1234/v1",
        "OPENAI_API_KEY": "secret-key",
        "EMBEDDING_MODEL_ID": "custom-embed",
        "EMBEDDING_DIMENSIONS": "512",
    })
    provider = OpenAICompatEmbeddings.from_settings(settings)
    assert provider.base_url == "http://my-host:1234/v1"
    assert provider.api_key == "secret-key"
    assert provider.model_id == "custom-embed"
    assert provider.dimensions == 512
    assert provider.fingerprint == "openai-compat-custom-embed-512"


def test_openai_compat_embeddings_calls_api():
    provider = OpenAICompatEmbeddings(
        base_url="http://localhost:1234/v1",
        api_key="test-key",
        model_id="gpustack/bge-m3-GGUF",
        dimensions=1024,
    )

    mock_resp = _make_mock_response({
        "data": [
            {"index": 1, "embedding": [0.4, 0.5, 0.6]},
            {"index": 0, "embedding": [0.1, 0.2, 0.3]},
        ]
    })

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        embeddings = provider.embed_documents(["doc1", "doc2"])
        assert len(embeddings) == 2
        # Verifica ordenación por índice
        assert embeddings[0] == [0.1, 0.2, 0.3]
        assert embeddings[1] == [0.4, 0.5, 0.6]

        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "http://localhost:1234/v1/embeddings"
        assert req.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["model"] == "gpustack/bge-m3-GGUF"
        assert payload["input"] == ["doc1", "doc2"]


def test_openai_compat_embeddings_empty_returns_empty():
    provider = OpenAICompatEmbeddings()
    with patch("urllib.request.urlopen") as mock_urlopen:
        assert provider.embed_documents([]) == []
        mock_urlopen.assert_not_called()


def test_openai_compat_embeddings_embed_query():
    provider = OpenAICompatEmbeddings()
    mock_resp = _make_mock_response({
        "data": [{"index": 0, "embedding": [0.9, 0.8, 0.7]}]
    })
    with patch("urllib.request.urlopen", return_value=mock_resp):
        vec = provider.embed_query("¿Hola?")
        assert vec == [0.9, 0.8, 0.7]


def test_openai_compat_llm_from_settings():
    settings = Settings.from_env({
        "OPENAI_BASE_URL": "http://my-host:1234/v1",
        "OPENAI_API_KEY": "llm-key",
        "LLM_MODEL_ID": "custom-llm",
    })
    llm = OpenAICompatLLM.from_settings(settings)
    assert llm.base_url == "http://my-host:1234/v1"
    assert llm.api_key == "llm-key"
    assert llm.model_id == "custom-llm"


def test_openai_compat_llm_generate():
    llm = OpenAICompatLLM(
        base_url="http://localhost:1234/v1",
        api_key="test-key",
        model_id="LFM2-2.6B-Exp",
    )

    mock_resp = _make_mock_response({
        "choices": [
            {"message": {"role": "assistant", "content": "Respuesta generada"}}
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
        result = llm.generate(
            [ChatMessage(role="user", content="¿Quién eres?")],
            temperature=0.3,
            max_tokens=250,
        )
        assert result.text == "Respuesta generada"
        assert result.usage == {"prompt_tokens": 10, "completion_tokens": 5}

        req = mock_urlopen.call_args[0][0]
        assert req.full_url == "http://localhost:1234/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["model"] == "LFM2-2.6B-Exp"
        assert payload["temperature"] == 0.3
        assert payload["max_tokens"] == 250
        assert payload["messages"] == [{"role": "user", "content": "¿Quién eres?"}]


def test_openai_compat_http_error():
    provider = OpenAICompatEmbeddings()
    fp = io.BytesIO(b"Bad Request")
    http_error = urllib.error.HTTPError(
        url="http://localhost:1234/v1/embeddings",
        code=400,
        msg="Bad Request",
        hdrs={},
        fp=fp,
    )
    with patch("urllib.request.urlopen", side_effect=http_error):
        with pytest.raises(ProviderError) as exc_info:
            provider.embed_documents(["fail"])
        assert exc_info.value.status == 400


def test_registry_creates_openai_compat():
    settings = Settings.from_env({
        "EMBEDDING_PROVIDER": "openai_compat",
        "LLM_PROVIDER": "openai_compat",
    })
    emb = registry.create("embedding", "openai_compat", settings)
    assert isinstance(emb, OpenAICompatEmbeddings)

    llm = registry.create("llm", "openai_compat", settings)
    assert isinstance(llm, OpenAICompatLLM)
