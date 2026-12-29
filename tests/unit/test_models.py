"""Проверки Ollama на границе HTTP."""

import json

import httpx
import pytest

from autorag.domain import DIMENSION, Problem
from autorag.ollama import Ollama


@pytest.mark.parametrize("cached", [True, False])
def test_model_lifecycle(cached: bool) -> None:
    tags = ["a", "b"] if cached else []
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        match request.url.path:
            case "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": n, "digest": "v1"} for n in tags]}
                )
            case "/api/pull":
                tags.append(json.loads(request.content)["model"])
                return httpx.Response(200, json={"status": "success"})
            case "/api/embed":
                return httpx.Response(200, json={"embeddings": [[1.0] * DIMENSION]})
            case "/api/chat":
                assert "tools" not in json.loads(request.content)
                data = json.dumps({"answer": "Ответ", "labels": [1]})
                return httpx.Response(200, json={"done": True, "message": {"content": data}})
            case _:
                raise AssertionError(request.url)

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        model = Ollama(client, "a", "b").prepare()
        assert calls.count("/api/pull") == (0 if cached else 2)
        assert model.model == "a@v1"
        assert model.generate("вопрос", []) == "Ответ [1]"
        tags.clear()
        with pytest.raises(Problem):
            model.embed(["запрос"])


@pytest.mark.parametrize("case", ["timeout", "offline", "json", "empty", "short", "zero", "count"])
def test_bad_model(case: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if case == "timeout":
            raise httpx.ReadTimeout("тайм-аут")
        if case == "offline":
            return httpx.Response(500, text="SECRET")
        if case == "json":
            return httpx.Response(200, content=b"bad")
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "a", "digest": "v1"}]})
        if case == "empty":
            return httpx.Response(200, json={"done": True, "message": {"content": " "}})
        values = {"zero": [[0.0] * DIMENSION], "short": [[1.0]], "count": []}
        return httpx.Response(200, json={"embeddings": values[case]})

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as client:
        model = Ollama(client, "a", "a")
        with pytest.raises(Problem) as failure:
            if case == "empty":
                model.generate("вопрос", [])
            else:
                model.prepare()
        assert failure.value.status == (504 if case == "timeout" else 503)
        assert "SECRET" not in str(failure.value)
