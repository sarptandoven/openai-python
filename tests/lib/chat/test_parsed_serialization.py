from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel

from openai import OpenAI, AsyncOpenAI
from tests.respx2 import MockRouter
from openai._compat import PYDANTIC_V1
from openai.types.chat import ParsedChatCompletion

from ...conftest import base_url

pytestmark = pytest.mark.skipif(PYDANTIC_V1, reason="serializer warnings are only reported by Pydantic v2")

INVOICE = {"invoice_number": "INV-001", "total_cents": 2500}


class Invoice(BaseModel):
    invoice_number: str
    total_cents: int


def mock_completion(respx2_mock: MockRouter, *, streaming: bool) -> None:
    content = json.dumps(INVOICE)
    if not streaming:
        completion = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        }
        respx2_mock.post("/chat/completions").mock(return_value=httpx2.Response(200, json=completion))
        return

    choices: list[dict[str, Any]] = [
        {"index": 0, "delta": {"role": "assistant", "content": content[:20]}, "finish_reason": None},
        {"index": 0, "delta": {"content": content[20:]}, "finish_reason": None},
        {"index": 0, "delta": {}, "finish_reason": "stop"},
    ]
    chunks = [
        {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 0, "model": "gpt-test", "choices": [c]}
        for c in choices
    ]
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    respx2_mock.post("/chat/completions").mock(
        return_value=httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})
    )


async def parse_invoice(
    sync: bool, streaming: bool, client: OpenAI, async_client: AsyncOpenAI
) -> ParsedChatCompletion[Invoice]:
    if sync:
        if streaming:
            with client.chat.completions.stream(model="gpt-test", messages=[], response_format=Invoice) as stream:
                return stream.get_final_completion()
        return client.chat.completions.parse(model="gpt-test", messages=[], response_format=Invoice)

    if streaming:
        async with async_client.chat.completions.stream(
            model="gpt-test", messages=[], response_format=Invoice
        ) as async_stream:
            return await async_stream.get_final_completion()
    return await async_client.chat.completions.parse(model="gpt-test", messages=[], response_format=Invoice)


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("streaming", [False, True], ids=["parse", "stream"])
async def test_parsed_completion_serializes_strictly(
    sync: bool, streaming: bool, client: OpenAI, async_client: AsyncOpenAI, respx2_mock: MockRouter
) -> None:
    mock_completion(respx2_mock, streaming=streaming)
    completion = await parse_invoice(sync, streaming, client, async_client)
    assert completion.choices[0].message.parsed == Invoice.model_validate(INVOICE)

    message = json.loads(completion.choices[0].message.model_dump_json(warnings="error"))
    assert message["parsed"] == INVOICE
    dumped = completion.model_dump_json(warnings="error")
    assert ParsedChatCompletion[Invoice].model_validate_json(dumped) == completion
    assert completion.model_dump(warnings="error")["choices"][0]["message"]["parsed"] == INVOICE
    # These warn by default, and the suite turns warnings into errors.
    data = json.loads(completion.to_json())
    assert data["choices"][0]["message"]["parsed"] == INVOICE
    assert completion.to_dict() == data


@pytest.mark.respx2(base_url=base_url)
def test_parsed_completion_still_reports_real_mismatches(client: OpenAI, respx2_mock: MockRouter) -> None:
    mock_completion(respx2_mock, streaming=False)
    completion = client.chat.completions.parse(model="gpt-test", messages=[], response_format=Invoice)
    parsed = completion.choices[0].message.parsed
    assert parsed is not None
    parsed.total_cents = "not-an-int"  # ty: ignore[invalid-assignment]

    with pytest.warns(UserWarning, match="Expected `int`"):
        completion.model_dump_json()
    with pytest.raises(ValueError, match="Expected `int`") as exc_info:
        completion.model_dump_json(warnings="error")
    assert "Expected `none`" not in str(exc_info.value)
