"""`parse(to=...)` on raw and streaming responses of endpoints that post-process their default type."""

from __future__ import annotations

import array
import base64
from typing import Any
from typing_extensions import Literal

import httpx2
import pytest
import pydantic

from openai import OpenAI, BaseModel, AsyncOpenAI
from openai.types import CreateEmbeddingResponse
from openai.pagination import SyncCursorPage, AsyncCursorPage

Endpoint = Literal["embeddings", "chat.completions.parse", "responses.parse", "files.list"]
Mode = Literal["raw", "streaming"]

CASES: list[tuple[Endpoint, Mode]] = [
    ("embeddings", "raw"),
    ("embeddings", "streaming"),
    ("chat.completions.parse", "raw"),
    ("chat.completions.parse", "streaming"),
    # `responses.with_streaming_response` has no `parse` method.
    ("responses.parse", "raw"),
    ("files.list", "raw"),
    ("files.list", "streaming"),
]

VALUES = [0.5, -1.0]
ENCODED = base64.b64encode(array.array("f", VALUES).tobytes()).decode("ascii")
LOCATION = '{"city":"Paris"}'


class Location(pydantic.BaseModel):
    city: str


class FileId(BaseModel):
    id: str


def file(file_id: str) -> dict[str, object]:
    return {
        "id": file_id,
        "object": "file",
        "bytes": 1,
        "created_at": 1,
        "filename": f"{file_id}.txt",
        "purpose": "assistants",
        "status": "processed",
    }


PATHS: dict[Endpoint, str] = {
    "embeddings": "/v1/embeddings",
    "chat.completions.parse": "/v1/chat/completions",
    "responses.parse": "/v1/responses",
    "files.list": "/v1/files",
}
BODIES: dict[str, dict[str, object]] = {
    "/v1/embeddings": {
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": ENCODED}],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    },
    "/v1/chat/completions": {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "logprobs": None,
                "message": {"role": "assistant", "content": LOCATION, "refusal": None},
            }
        ],
    },
    "/v1/responses": {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-4o",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": LOCATION, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    },
    "/v1/files": {"object": "list", "data": [file("file-1")], "has_more": True},
}
LAST_FILES_PAGE = {"object": "list", "data": [file("file-2")], "has_more": False}


def handler(request: httpx2.Request) -> httpx2.Response:
    if request.url.params.get("after") == "file-1":
        return httpx2.Response(200, json=LAST_FILES_PAGE)
    return httpx2.Response(200, json=BODIES[request.url.path])


def make_client() -> OpenAI:
    return OpenAI(
        api_key="synthetic",
        base_url="https://sdk-test.example/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler), trust_env=False),
    )


def make_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key="synthetic",
        base_url="https://sdk-test.example/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler), trust_env=False),
    )


def call(client: OpenAI | AsyncOpenAI, endpoint: Endpoint, mode: Mode) -> Any:
    resource: Any = {
        "embeddings": client.embeddings,
        "chat.completions.parse": client.chat.completions,
        "responses.parse": client.responses,
        "files.list": client.files,
    }[endpoint]
    wrapper = getattr(resource, f"with_{mode}_response")
    if endpoint == "embeddings":
        # No `encoding_format`, so the SDK requests base64 and its post-parser decodes it.
        return wrapper.create(model="text-embedding-3-small", input="hi")
    if endpoint == "chat.completions.parse":
        return wrapper.parse(model="gpt-4o", messages=[{"role": "user", "content": "hi"}], response_format=Location)
    if endpoint == "responses.parse":
        return wrapper.parse(model="gpt-4o", input="hi", text_format=Location)
    return wrapper.list()


def assert_post_parsed(endpoint: Endpoint, parsed: Any) -> None:
    if endpoint == "embeddings":
        assert parsed.data[0].embedding == VALUES
    elif endpoint == "chat.completions.parse":
        assert parsed.choices[0].message.parsed == Location(city="Paris")
    elif endpoint == "responses.parse":
        assert parsed.output_parsed == Location(city="Paris")


@pytest.mark.parametrize("endpoint,mode", CASES)
def test_parse_to_plain_type_after_default_parse(endpoint: Endpoint, mode: Mode) -> None:
    with make_client() as client:
        if mode == "raw":
            response = call(client, endpoint, mode)
            parsed = response.parse()
            as_dict = response.parse(to=dict)
            as_http = response.parse(to=httpx2.Response)
        else:
            with call(client, endpoint, mode) as response:
                parsed = response.parse()
                as_dict = response.parse(to=dict)
                as_http = response.parse(to=httpx2.Response)

        assert_post_parsed(endpoint, parsed)
        if endpoint == "files.list":
            assert [item.id for item in parsed] == ["file-1", "file-2"]
        assert as_dict == BODIES[PATHS[endpoint]]
        assert as_http is response.http_response


@pytest.mark.parametrize("endpoint,mode", CASES)
async def test_async_parse_to_plain_type_after_default_parse(endpoint: Endpoint, mode: Mode) -> None:
    async with make_async_client() as client:
        if mode == "raw":
            response = await call(client, endpoint, mode)
            parsed = response.parse()
            as_dict = response.parse(to=dict)
            as_http = response.parse(to=httpx2.Response)
        else:
            async with call(client, endpoint, mode) as response:
                parsed = await response.parse()
                as_dict = await response.parse(to=dict)
                as_http = await response.parse(to=httpx2.Response)

        assert_post_parsed(endpoint, parsed)
        if endpoint == "files.list":
            assert [item.id async for item in parsed] == ["file-1", "file-2"]
        assert as_dict == BODIES[PATHS[endpoint]]
        assert as_http is response.http_response


# A model `to` still gets the post-parser: the endpoint's own type keeps base64 decoding,
# and a custom page type keeps auto-pagination.
def test_parse_to_model_keeps_post_parser() -> None:
    with make_client() as client:
        embeddings = client.embeddings.with_raw_response.create(model="text-embedding-3-small", input="hi")
        assert embeddings.parse(to=CreateEmbeddingResponse).data[0].embedding == VALUES

        with client.files.with_streaming_response.list() as files:
            page = files.parse(to=SyncCursorPage[FileId])
        assert [item.id for item in page] == ["file-1", "file-2"]


async def test_async_parse_to_model_keeps_post_parser() -> None:
    async with make_async_client() as client:
        async with client.embeddings.with_streaming_response.create(
            model="text-embedding-3-small", input="hi"
        ) as embeddings:
            parsed = await embeddings.parse(to=CreateEmbeddingResponse)
        assert parsed.data[0].embedding == VALUES

        files = await client.files.with_raw_response.list()
        page = files.parse(to=AsyncCursorPage[FileId])
        assert [item.id async for item in page] == ["file-1", "file-2"]
