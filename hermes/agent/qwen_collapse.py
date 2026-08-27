"""Detect Qwen3.8-Flash-Next punctuation/emoji collapse.

Always-thinking + punchy copy (Hormozi, hype) can leave coherent prose and
then spiral into ``!!!``, hashtags, and dingbats — same family as the
in-band "wait hold on / clean version follows" fake recovery. Hermes
retries once instead of delivering the soup.
"""

from __future__ import annotations

import re

_BANG_RUN = re.compile(r"!{6,}")
_HASH_YELL = re.compile(r"#[A-Z][A-Z0-9_]{2,}")
_EMOJI = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F1E0-\U0001F1FF]"
)
_DINGBAT = re.compile(r"[✔✅❗‼⬇👇⬆🔝➕➡️∞✔☑✨🔥💯🚀😂🙏💰💸🤑😩☑️🧾❗]")
# In-band fake recovery — sufficient on its own. Bare "hold on" is too common
# in real copy to use as a trigger.
_FAKE_RECOVERY = re.compile(
    r"(?i)(?:"
    r"no wait|stop right there|clean version follows|"
    r"ignore everything|stopping silliness|done messing around|"
    r"for reals|nothing else matters|lol my point|"
    r"that sentence above|wait.{0,40}sorry|"
    r"enough rambling"
    r")"
)

QWEN_COLLAPSE_NUDGE = (
    "[System: Your previous reply collapsed into rambling, emoji, "
    "hashtags, or punctuation spam. Discard it. Rewrite the full "
    "answer in clean prose. Short sentences. No emojis, no hashtags, "
    "no 'wait / hold on / clean version follows' asides.]"
)


def _collapse_start(text: str) -> int | None:
    """Byte index of the first collapse signal, or None if the text is clean."""
    t = text or ""
    hits: list[int] = []
    m = _BANG_RUN.search(t)
    if m:
        hits.append(m.start())
    n = 0
    idx = 0
    while True:
        i = t.find("!!!", idx)
        if i < 0:
            break
        n += 1
        if n >= 4:
            hits.append(i)
            break
        idx = i + 1
    hashes = list(_HASH_YELL.finditer(t))
    if len(hashes) >= 2:
        hits.append(hashes[1].start())
    emo = 0
    for em in _EMOJI.finditer(t):
        emo += 1
        if emo >= 6:
            hits.append(em.start())
            break
    ding = 0
    for dm in _DINGBAT.finditer(t):
        ding += 1
        if ding >= 6:
            hits.append(dm.start())
            break
    m = _FAKE_RECOVERY.search(t)
    if m:
        hits.append(m.start())
    pos = 0
    for part in re.split(r"([.!?\n]+)", t):
        if part and not re.fullmatch(r"[.!?\n]+", part) and len(part.strip()) >= 420:
            hits.append(pos)
            break
        pos += len(part)
    return min(hits) if hits else None


def looks_like_qwen_collapse(text: str) -> bool:
    """True when visible text has left prose and entered token salad."""
    t = (text or "").strip()
    if len(t) < 120:
        return False
    return _collapse_start(t) is not None


# ~1000 tokens. The live runaway was 3785 reasoning tokens / 0 content.
REASONING_RUNAWAY_CHARS = 4000


def looks_like_qwen_reasoning_runaway(text: str) -> bool:
    """True when thinking is soup or has burned the answer budget."""
    t = text or ""
    if len(t) >= REASONING_RUNAWAY_CHARS:
        return True
    if len(t) >= 120 and looks_like_qwen_collapse(t):
        return True
    return False


def clean_prefix_before_collapse(text: str, min_chars: int = 180) -> str | None:
    """Return the prose before soup, or None if there isn't enough to keep."""
    t = (text or "").strip()
    start = _collapse_start(t)
    if start is None:
        return None
    prefix = t[:start].rstrip()
    boundary = max(
        prefix.rfind("\n\n"),
        prefix.rfind(". "),
        prefix.rfind("! "),
        prefix.rfind("? "),
    )
    if boundary >= min_chars // 2:
        prefix = prefix[: boundary + 1].strip()
    if looks_like_qwen_collapse(prefix):
        kept: list[str] = []
        for para in re.split(r"\n\n+", prefix):
            para = para.strip()
            if not para:
                continue
            trial = "\n\n".join(kept + [para]) if kept else para
            if looks_like_qwen_collapse(trial):
                break
            kept.append(para)
        prefix = "\n\n".join(kept).strip()
    paras = [p.strip() for p in re.split(r"\n\n+", prefix) if p.strip()]
    while paras:
        last = paras[-1]
        if last.count("!!") >= 1 or last.count("...") >= 2:
            paras.pop()
            continue
        break
    prefix = "\n\n".join(paras).strip()
    if len(prefix) < min_chars:
        return None
    return prefix
