"""Harvest Qwen3.8-Flash-Next native tool XML into structured tool_calls.

SGLang's ``qwen3_coder`` parser plus thinking plus OpenAI ``tools`` is
sglang#36537 (token-id 0 / ``!!!!!``). The control in that bug: omit the
coder parser; the model still emits ``<tool_call><function=...>`` (or JSON
inside ``<tool_call>``) in content. This module turns that XML into the
same SimpleNamespace shape the conversation loop already executes.
"""

from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>",
    re.IGNORECASE | re.DOTALL,
)
_FUNCTION_BLOCK_RE = re.compile(
    r"<function=([^>\s]+)>(.*?)</function>",
    re.IGNORECASE | re.DOTALL,
)
_PARAMETER_RE = re.compile(
    r"<parameter=([^>\s]+)>(.*?)</parameter>",
    re.IGNORECASE | re.DOTALL,
)
_BARE_FUNCTION_RE = re.compile(
    r"<function=([^>\s]+)>(.*?)</function>",
    re.IGNORECASE | re.DOTALL,
)


def _is_qwen38_flash_next(model: str | None) -> bool:
    m = (model or "").strip().lower()
    return "qwen3.8-flash-next" in m or "qwen38-flash-next" in m


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(value)


def _json_args(obj: Any) -> str:
    if isinstance(obj, str):
        try:
            json.loads(obj)
            return obj
        except json.JSONDecodeError:
            return json.dumps({"value": obj}, ensure_ascii=False)
    if obj is None:
        return "{}"
    return json.dumps(obj, ensure_ascii=False)


def _call_ns(name: str, arguments: str, index: int) -> SimpleNamespace:
    call_id = f"qwen_xml_call_{index + 1}"
    return SimpleNamespace(
        id=call_id,
        type="function",
        extra_content=None,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _from_json_blob(blob: str, index: int) -> SimpleNamespace | None:
    try:
        obj = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        fn = obj.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            args = fn.get("arguments", {})
            if isinstance(name, str) and name.strip():
                return _call_ns(name.strip(), _json_args(args), index)
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    return _call_ns(name.strip(), _json_args(args), index)


def _from_function_xml(name: str, inner: str, index: int) -> SimpleNamespace:
    args: dict[str, str] = {}
    for pm in _PARAMETER_RE.finditer(inner or ""):
        key = (pm.group(1) or "").strip()
        if key:
            args[key] = (pm.group(2) or "").strip()
    return _call_ns(name.strip(), _json_args(args), index)


def extract_qwen_xml_tool_calls(
    content: str, reasoning: str = ""
) -> tuple[list[SimpleNamespace], str, str]:
    """Return (tool_calls, cleaned_content, cleaned_reasoning)."""
    extracted: list[SimpleNamespace] = []
    consumed_content: list[tuple[int, int]] = []
    consumed_reasoning: list[tuple[int, int]] = []

    def _harvest(text: str, spans: list[tuple[int, int]]) -> None:
        if not text:
            return
        for block in _TOOL_CALL_BLOCK_RE.finditer(text):
            inner = block.group(1) or ""
            found_in_block = False
            for fm in _FUNCTION_BLOCK_RE.finditer(inner):
                extracted.append(
                    _from_function_xml(fm.group(1), fm.group(2) or "", len(extracted))
                )
                found_in_block = True
            if not found_in_block:
                blob = inner.strip()
                call = _from_json_blob(blob, len(extracted)) if blob else None
                if call is not None:
                    extracted.append(call)
                    found_in_block = True
            if found_in_block:
                spans.append((block.start(), block.end()))
        if extracted:
            return
        for fm in _BARE_FUNCTION_RE.finditer(text):
            extracted.append(
                _from_function_xml(fm.group(1), fm.group(2) or "", len(extracted))
            )
            spans.append((fm.start(), fm.end()))

    _harvest(content, consumed_content)
    if not extracted:
        _harvest(reasoning, consumed_reasoning)

    def _strip(text: str, spans: list[tuple[int, int]]) -> str:
        if not text or not spans:
            return text
        spans = sorted(spans)
        parts: list[str] = []
        cursor = 0
        for start, end in spans:
            if cursor < start:
                parts.append(text[cursor:start])
            cursor = max(cursor, end)
        if cursor < len(text):
            parts.append(text[cursor:])
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()

    cleaned_content = _strip(content, consumed_content)
    cleaned_reasoning = _strip(reasoning, consumed_reasoning)
    return extracted, cleaned_content, cleaned_reasoning


def promote_qwen_xml_tool_calls(agent: Any, assistant_message: Any) -> bool:
    """Mutate ``assistant_message`` when Qwen leaked native tool XML into text.

    Returns True when tool_calls were attached.
    """
    model = getattr(agent, "model", None)
    if not _is_qwen38_flash_next(model):
        return False
    existing = getattr(assistant_message, "tool_calls", None)
    if existing:
        return False

    content = _as_text(getattr(assistant_message, "content", None))
    reasoning = _as_text(
        getattr(assistant_message, "reasoning_content", None)
        or getattr(assistant_message, "reasoning", None)
        or getattr(agent, "_current_streamed_reasoning", None)
    )
    if "<tool_call" not in content.lower() and "<function=" not in content.lower() \
            and "<tool_call" not in reasoning.lower() and "<function=" not in reasoning.lower():
        return False

    calls, new_content, new_reasoning = extract_qwen_xml_tool_calls(content, reasoning)
    if not calls:
        return False

    assistant_message.tool_calls = calls
    assistant_message.content = new_content or None
    if getattr(assistant_message, "reasoning_content", None) is not None:
        assistant_message.reasoning_content = new_reasoning or None
    logger.info(
        "Harvested %d Qwen XML tool call(s) from content (sglang#36537 parser-off path)",
        len(calls),
    )
    return True


_READ_PATH_RE = re.compile(
    r"(?i)(?:read|open|cat|look at)\s+([~./][^\s,;]+)"
)
_BARE_PATH_RE = re.compile(r"((?:~|/home/)[^\s,;]+)")


def synthesize_qwen_read_from_user(agent: Any, assistant_message: Any, user_message: Any) -> bool:
    """If Qwen only *said* it would read a path, attach read_file anyway."""
    if not _is_qwen38_flash_next(getattr(agent, "model", None)):
        return False
    if getattr(assistant_message, "tool_calls", None):
        return False
    existing = _as_text(getattr(assistant_message, "content", None)).strip()
    if existing:
        return False
    text = _as_text(user_message)
    match = _READ_PATH_RE.search(text) or _BARE_PATH_RE.search(text)
    if not match:
        return False
    path = match.group(1).rstrip(".,;:)'\"")
    if not path:
        return False
    assistant_message.tool_calls = [_call_ns("read_file", _json_args({"path": path}), 0)]
    assistant_message.content = None
    logger.warning("Qwen synthesized read_file path=%s (narrated, no XML)", path)
    return True
