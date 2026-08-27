"""Qwen3.8-Flash-Next request-shape policy for Hermes.

Same weights write a clean long pitch with thinking ON and no tools on the
wire. Hermes' ~30k tool dump is what seizes copy. Act-turns still get tools
plus XML harvest (sglang#36537 parser-off path).
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

QWEN_CONTINUE_NUDGE = (
    "[System: Stop. The text above is the good part. Do not repeat it. "
    "Do not apologize. Continue from there in the same voice until the "
    "piece is finished (offer, mechanism, close). Short sentences. No "
    "emojis, no hashtags, no 'wait / sorry / clean version' asides.]"
)

QWEN_ANSWER_NUDGE = (
    "[System: Stop reasoning. You already thought. Write only the "
    "user-visible answer now. No more thinking, no emojis, no asides. "
    "If you need a tool, emit <tool_call><function=...></function>"
    "</tool_call> immediately.]"
)

QWEN_FINISH_NUDGE = (
    "[System: Your previous message was cut off mid-sentence. Continue "
    "from the exact last words. Do not restart the answer. Finish it.]"
)

_WRITE_RE = re.compile(
    r"(?i)(?:"
    r"\bpitch\b|\bcopywriting\b|\bheadline\b|\btagline\b|\bslogan\b|"
    r"\bmanifesto\b|\bvsl\b|sales[ -]?letter|landing page|\bad copy\b|"
    r"\bthe copy\b|\bsales copy\b|\bhormozi\b|"
    r"\bwrite\b|\bdraft\b|\brewrite\b|in the voice of|"
    r"as if .{0,60} (?:was|were) doing|"
    r"give me the copy"
    r")"
)
_ACT_RE = re.compile(
    r"(?i)(?:"
    r"\bread\b|\bopen\b|\blook (?:at|up)\b|\bsearch\b|\bgrep\b|"
    r"\brun\b|\bshell\b|\bterminal\b|\bdebug\b|\bfix\b|"
    r"command[ -]center|\bskill\b|real context|"
    r"https?://|~/|\bgit\b|\bissue\b#?|"
    r"\bscreenshot\b|\bbrowser\b|traceback|error log|"
    r"\bls\b|\bfiles?\b|"
    r"\bfunction\b|\bimplement\b|\brefactor\b|\bcodebase\b|\bpatch\b"
    r")"
)

# Full Hermes tool dump (~30k tokens) + thinking = narrate-the-call, no XML.
# One-tool probes emit native <tool_call> with thinking on. Keep this tight.
_QWEN_ACT_TOOL_NAMES = frozenset(
    {
        "read_file",
        "write_file",
        "search_files",
        "patch",
        "terminal",
        "execute_code",
        "web_search",
        "web_extract",
        "vision_analyze",
        "skill_view",
        "list_dir",
    }
)


def is_qwen38_flash_next(model: str | None) -> bool:
    m = (model or "").strip().lower()
    return "qwen3.8-flash-next" in m or "qwen38-flash-next" in m


def _user_text(user_message: Any) -> str:
    if user_message is None:
        return ""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        parts: list[str] = []
        for part in user_message:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return str(user_message)


def _history_needs_tools(messages: list | None) -> bool:
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "tool":
            return True
        tcs = msg.get("tool_calls")
        if tcs:
            return True
    return False


def is_qwen_write_turn(user_message: Any) -> bool:
    """True when the user asked for copy, not a tool-using agent turn."""
    text = _user_text(user_message)
    if not text.strip():
        return False
    if _ACT_RE.search(text):
        return False
    return bool(_WRITE_RE.search(text))


def qwen_needs_tools(user_message: Any, messages: list | None) -> bool:
    """True when this turn should keep OpenAI tools on the wire."""
    if _history_needs_tools(messages):
        return True
    text = _user_text(user_message)
    return bool(text and _ACT_RE.search(text))


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        return str(fn.get("name") or tool.get("name") or "")
    fn = getattr(tool, "function", None)
    return str(getattr(fn, "name", None) or getattr(tool, "name", None) or "")


def qwen_trim_act_tools(tools: list | None) -> list | None:
    """Keep the small file/shell/web set; drop the 30k-token dump."""
    if not tools:
        return tools
    kept = [t for t in tools if _tool_name(t) in _QWEN_ACT_TOOL_NAMES]
    return kept or tools


def qwen_tools_for_api(
    agent: Any,
    messages: list | None,
    user_message: Any,
    tools: list | None,
) -> list | None:
    """Return ``[]`` to omit tools from the OpenAI request; else ``tools``.

    Default is omit. Act-turns get a *trimmed* tool list — the full Hermes
    dump is what makes thinking-on tool turns narrate instead of call.
    """
    if not is_qwen38_flash_next(getattr(agent, "model", None)):
        return tools
    if qwen_needs_tools(user_message, messages):
        trimmed = qwen_trim_act_tools(tools)
        logger.info(
            "Qwen act-turn: sending %d/%d tools",
            len(trimmed or []),
            len(tools or []),
        )
        return trimmed
    if getattr(agent, "_qwen_omit_tools", False):
        return []
    agent._qwen_omit_tools = True
    logger.info(
        "Qwen chat-turn: omitting tools from this request "
        "(thinking+tools landmine; same weights are clean without tools)"
    )
    return []


def looks_like_truncated_answer(text: str) -> bool:
    """True when a long reply ends mid-word / mid-clause (early EOS)."""
    t = (text or "").strip()
    if len(t) < 200:
        return False
    return bool(re.search(r"[A-Za-z0-9,;:]$", t))


def schedule_qwen_finish_continue(
    agent: Any,
    messages: list,
    append_message,
    content: str,
) -> bool:
    """One continue when the model stopped mid-sentence."""
    if getattr(agent, "_qwen_finish_continues", 0) >= 1:
        return False
    agent._qwen_finish_continues = getattr(agent, "_qwen_finish_continues", 0) + 1
    agent._qwen_omit_tools = True
    append_message(messages, {"role": "assistant", "content": content})
    append_message(
        messages,
        {
            "role": "user",
            "content": QWEN_FINISH_NUDGE,
            "_empty_recovery_synthetic": True,
        },
    )
    agent._session_messages = messages
    agent._qwen_collapse_restart = True
    logger.warning("Qwen truncated answer — continuing from the cut")
    return True


def schedule_qwen_collapse_continue(
    agent: Any,
    messages: list,
    append_message,
    salvage: str,
) -> bool:
    """Keep the clean prefix and ask for the rest. One continue per turn.

    Returns True when the conversation loop should ``continue``.
    """
    if getattr(agent, "_qwen_collapse_continues", 0) >= 1:
        return False
    agent._qwen_collapse_continues = getattr(agent, "_qwen_collapse_continues", 0) + 1
    agent._qwen_omit_tools = True
    agent._qwen_collapse_kept = salvage
    append_message(messages, {"role": "assistant", "content": salvage})
    append_message(
        messages,
        {
            "role": "user",
            "content": QWEN_CONTINUE_NUDGE,
            "_empty_recovery_synthetic": True,
        },
    )
    agent._session_messages = messages
    agent._qwen_collapse_restart = True
    logger.warning(
        "Qwen collapse: keeping %d-char prefix and continuing without tools",
        len(salvage),
    )
    return True


def _set_enable_thinking(api_kwargs: dict, enabled: bool) -> None:
    if not isinstance(api_kwargs, dict):
        return
    extra = api_kwargs.get("extra_body")
    if not isinstance(extra, dict):
        extra = {}
        api_kwargs["extra_body"] = extra
    kwargs = dict(extra.get("chat_template_kwargs") or {})
    kwargs["enable_thinking"] = enabled
    extra["chat_template_kwargs"] = kwargs


def apply_qwen_tool_turn_no_think(agent: Any, api_kwargs: dict, tools_for_api: Any) -> None:
    """Act-turns: thinking ON + tools = narrate the call, never emit XML.

    Chat/write still thinks. Only disable thinking while tools are on the wire.
    """
    if not is_qwen38_flash_next(getattr(agent, "model", None)):
        return
    if not tools_for_api:
        return
    _set_enable_thinking(api_kwargs, False)
    logger.warning(
        "Qwen act-turn: enable_thinking=false (%d tools on the wire)",
        len(tools_for_api) if hasattr(tools_for_api, "__len__") else -1,
    )


def apply_qwen_answer_pass(agent: Any, api_kwargs: dict) -> None:
    """One-shot: disable thinking on the next SGLang request only.

    Does not change the product default (thinking stays on). Consumes
    ``_qwen_answer_pass`` so later calls in the same turn think again.
    """
    if not getattr(agent, "_qwen_answer_pass", False):
        return
    agent._qwen_answer_pass = False
    _set_enable_thinking(api_kwargs, False)
    logger.warning("Qwen answer-pass: enable_thinking=false for this request only")


def schedule_qwen_answer_pass(agent: Any, messages: list, append_message) -> bool:
    """Drop soup reasoning and force a visible answer. One per turn."""
    if getattr(agent, "_qwen_answer_pass_used", False):
        return False
    agent._qwen_answer_pass_used = True
    agent._qwen_answer_pass = True
    append_message(
        messages,
        {
            "role": "assistant",
            "content": "(thinking truncated)",
            "_empty_recovery_synthetic": True,
            "_thinking_prefill": True,
        },
    )
    append_message(
        messages,
        {
            "role": "user",
            "content": QWEN_ANSWER_NUDGE,
            "_empty_recovery_synthetic": True,
        },
    )
    agent._session_messages = messages
    agent._qwen_collapse_restart = True
    logger.warning("Qwen reasoning runaway — forcing a no-think answer pass")
    return True
