import time
from typing import Any, Callable

import httpx
from gigachat.exceptions import RateLimitError, ResponseError, ServerError
from langchain.agents import AgentState
from langchain.agents.middleware import (
    ModelRequest,
    ModelResponse,
    after_model,
    before_model,
    wrap_model_call,
    wrap_tool_call,
)
from langchain.messages import RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime

MAX_TURNS = 5


def shorten(text, limit=100):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + "..."


@wrap_tool_call
def log_tool_call(request, handler):
    result = handler(request)
    args = " ".join(f"{name}={shorten(value)}" for name, value in request.tool_call["args"].items())
    print(f"[tool] {request.tool_call['name']} {args} -> {shorten(result.content)}")
    return result


@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Ошибка инструмента: {e}",
            name=request.tool_call["name"],
            tool_call_id=request.tool_call["id"],
            status="error",
        )


@wrap_model_call
def retry_model(
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request)
        except (RateLimitError, ServerError, httpx.TransportError) as e:
            if attempt == 2:
                raise
            print(f"[model] попытка {attempt + 1}/3, ошибка: {shorten(e)}")
            time.sleep(2 * (attempt + 1))
        except ResponseError as e:
            if e.status_code == 402:
                raise RuntimeError("Закончились токены GigaChat для выбранной модели") from e
            raise


@before_model
def trim_messages(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    messages = state["messages"]
    questions = [i for i, message in enumerate(messages) if message.type == "human"]

    if len(questions) <= MAX_TURNS:
        return None

    return {
        "messages": [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            *messages[questions[-MAX_TURNS]:],
        ]
    }


@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"[model] запрос, сообщений в истории: {len(state['messages'])}")
    return None


@after_model
def log_response(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    names = [call["name"] for call in state["messages"][-1].tool_calls]
    print(f"[model] выбраны tools: {', '.join(names)}" if names else "[model] готов ответ")
    return None
