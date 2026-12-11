import json
import os

import chainlit as cl
import dotenv
import httpx

dotenv.load_dotenv()

from agents import (
    InputGuardrailTripwireTriggered,
    Runner,
    SQLiteSession,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from nutrition_agent import exa_search_mcp, nutrition_agent
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent


class _ThoughtSignatureStream(httpx.AsyncByteStream):
    """Captures Gemini tool-call thought signatures from SSE/JSON responses."""

    def __init__(self, inner: httpx.AsyncByteStream, sigs: dict[str, dict]):
        self._inner = inner
        self._sigs = sigs
        self._buf = b""

    async def __aiter__(self):
        async for chunk in self._inner:
            self._buf += chunk
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                self._scan(line)
            yield chunk
        if self._buf:
            self._scan(self._buf)

    def _scan(self, line: bytes) -> None:
        raw = line.strip()
        if raw.startswith(b"data: "):
            raw = raw[6:]
        if not raw or raw == b"[DONE]" or not raw.startswith(b"{"):
            return
        try:
            payload = json.loads(raw)
        except ValueError:
            return
        for choice in payload.get("choices") or []:
            for key in ("delta", "message"):
                part = choice.get(key) or {}
                for tc in part.get("tool_calls") or []:
                    if tc.get("id") and tc.get("extra_content"):
                        self._sigs[tc["id"]] = tc["extra_content"]

    async def aclose(self) -> None:
        await self._inner.aclose()


class _ThoughtSignatureTransport(httpx.AsyncBaseTransport):
    """Re-attaches Gemini thought_signature extra_content on tool-call follow-up turns."""

    def __init__(self):
        self._inner = httpx.AsyncHTTPTransport()
        self._sigs: dict[str, dict] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        headers = [
            (k, v)
            for k, v in request.headers.raw
            if k.lower() not in (b"accept-encoding", b"content-length")
        ]
        headers.append((b"accept-encoding", b"identity"))
        body = request.content
        if (
            request.method == "POST"
            and request.url.path.endswith("/chat/completions")
            and body
        ):
            data = json.loads(body)
            changed = False
            for msg in data.get("messages") or []:
                for tc in msg.get("tool_calls") or []:
                    sig = self._sigs.get(tc.get("id"))
                    if sig and "extra_content" not in tc:
                        tc["extra_content"] = sig
                        changed = True
            if changed:
                body = json.dumps(data).encode("utf-8")
        if body:
            headers.append((b"content-length", str(len(body)).encode("ascii")))
        new_req = httpx.Request(
            request.method, request.url, headers=headers, content=body
        )
        resp = await self._inner.handle_async_request(new_req)
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            stream=_ThoughtSignatureStream(resp.stream, self._sigs),
            extensions=resp.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def _configure_llm_client() -> None:
    """Use Gemini's OpenAI-compatible API when GEMINI_API_KEY (or a Google key) is configured."""
    openai_key = os.getenv("OPENAI_API_KEY", "")
    gemini_key = os.getenv("GEMINI_API_KEY") or (
        openai_key if openai_key.startswith(("AQ.", "AIza")) else ""
    )
    if not gemini_key:
        return

    if not os.getenv("OPENAI_DEFAULT_MODEL") or os.getenv(
        "OPENAI_DEFAULT_MODEL", ""
    ).startswith("gpt-"):
        os.environ["OPENAI_DEFAULT_MODEL"] = "gemini-3.5-flash-lite"

    client = AsyncOpenAI(
        api_key=gemini_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        http_client=httpx.AsyncClient(
            transport=_ThoughtSignatureTransport(), timeout=90.0
        ),
    )
    set_default_openai_client(client, use_for_tracing=False)
    set_default_openai_api("chat_completions")
    set_tracing_disabled(True)


_configure_llm_client()


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Banana calories",
            message="How many calories are in a medium banana?",
        ),
        cl.Starter(
            label="Full English breakfast",
            message="How many calories in a full English breakfast?",
        ),
        cl.Starter(
            label="Oatmeal berry bowl",
            message="Break down the ingredients and calories for an oatmeal bowl with blueberries, banana, and chia seeds.",
        ),
        cl.Starter(
            label="Avocado toast & eggs",
            message="How many calories are in two slices of whole-grain avocado toast with poached eggs?",
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    session_id = cl.user_session.get("id") or "conversation_history"
    session = SQLiteSession(session_id)
    cl.user_session.set("agent_session", session)
    # This is the only change in this file compared to the chatbot/agentic_chatbot.py file
    await exa_search_mcp.connect()


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")

    result = Runner.run_streamed(
        nutrition_agent,
        message.content,
        session=session,
    )

    msg = cl.Message(content="")
    try:
        async for event in result.stream_events():
            # Stream final message text to screen
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments
                    print(
                        f"\nTool call: {
                            event.data.item.name} with args: {
                            event.data.item.arguments}"
                    )

        if msg.content:
            await msg.update()
        elif result.final_output:
            await cl.Message(content=str(result.final_output)).send()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I'm a nutrition assistant and can only answer food, meal, and calorie questions. Try asking something like: *How many calories in a banana?*"
        ).send()
    except Exception as exc:
        print(f"Error handling message: {exc}")
        await cl.Message(
            content=f"Sorry, I ran into an error processing your request: {exc}"
        ).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    else:
        return None
