# Known issues — Qwen3.8-Flash-Next as an assistant (SGLang day-0)

Status: **harness deployed** (parser-off + Hermes recovery). Upstream
[sglang#36537](https://github.com/sgl-project/sglang/issues/36537) is not fixed.

## 1. Token-0 `!!!!!` loop (thinking + tools + `qwen3_coder`)

**Symptom.** Mid-session, agentic requests stream `!!!!!!!!` until `max_tokens`.
Spec accept-rate (if MTP is on) drops to 0.00. Fresh short prompts can still
work alongside the broken ones.

**Cause.** SGLang `--tool-call-parser qwen3_coder` plus thinking plus OpenAI
`tools` emits token id 0 in a tight loop. Qwen's vocab decodes 0 as `!`.
`--tool-call-parser auto` is not safe: the chat template still selects
`qwen3_coder`.

Public dual-Spark recipes document this and work around it by **turning
thinking off** on tool-carrying sessions.

**Harness control (this repo).**

- Server: `--tool-call-parser hermes` (never `qwen3_coder` / `auto`).
- Client: harvest native `<tool_call><function=…>` (or JSON inside
  `<tool_call>`) into structured `tool_calls`.
- Chat/write: thinking **on**, tools **off**.
- Act-turns: trimmed tool allowlist + `enable_thinking: false` for that
  request. If the model only narrates “I’ll read `~/path`”, synthesize
  `read_file` from the prompt.

There is still no day-0 SGLang flag that yields thinking **and** native
structured `tool_calls` together. Cap agent temperature ≤ 0.7; residual
loops have been seen at the checkpoint default 1.0.

## 2. Reasoning runaway (thinking eats `max_tokens`)

**Symptom.** Simple follow-ups sit in the thinking pane for minutes. Server
logs show decode at ~20 tok/s, `completion_tokens` in the thousands,
`reasoning_tokens` ≈ all of them, visible content empty. The client then
does a “thinking-only prefill” and asks the model to think **again**.

**Cause.** Always-thinking + a large Hermes tool schema. `max_tokens` is
shared with hidden reasoning. Hermes' default empty-think recovery replays
the soup.

**Harness control.**

- Watch the **reasoning** stream, not just visible tokens.
- Abort around ~4k characters of CoT with no answer, or if thinking matches
  the copy-collapse detector.
- **Any** Qwen think-with-no-content (including short follow-ups) skips
  Hermes' “think again” prefill and does one **answer pass**:
  `enable_thinking: false` for that request only. Product default stays
  thinking on.

## 3. Copy collapse (`!!!` / emoji / “clean version follows”)

**Symptom.** A coherent opening, then a 600-character run-on, then
`wait sorry` / hashtags / dingbats. `finish_reason=stop` well under
`max_tokens`, or the user hits stop at ~30s.

**Cause.** Thinking-mode + punchy long-form. Instruct-style
`presence_penalty` 1.5 (or 0.5 + frequency + high repetition) clips
mid-sentence (`...`). Zero repetition lets intensifiers (`!!!`) run away.
A ~30k-token tool dump on a write prompt makes it worse. The same
weights with **no tools** write a clean long pitch.

**Harness control.**

- **Default: no tools on the wire.** Chat/copy follow-ups omit the ~30k
  Hermes tool dump. Tools return when the user asked to act
  (read/search/run/fix/files/URLs/“real context”) or the thread already
  has tool calls.
- Abort the stream on collapse; keep the clean prefix; continue **once**.
- Mid-sentence `stop` (reply ends on a letter): continue once from the cut.
- Sampling: temperature 0.7, presence 0, repetition 1.0.

## 6. Desktop follow-up opens a blank session

**Symptom.** First answer looks fine. The next message is a new empty
chat; the old reply is “gone” (it is still in SQLite, ended
`ws_orphan_reap`).

**Cause.** Hermes Desktop websocket drop (laptop sleep, Tailscale blip,
stream end). Default `dashboard.ws_orphan_reap_grace_s` is **20 seconds**.

**Harness control.** Set `dashboard.ws_orphan_reap_grace_s: 3600` and
restart Hermes. `0` disables the reaper.

## 4. `Completions.create() unexpected keyword top_k`

**Symptom.** Hermes 400 / TypeError before any tokens.

**Cause.** `top_k` and `repetition_penalty` are not legal
`Completions.create()` kwargs. They must ride `extra_body`. YAML
`model.extra_body.top_k` can get flattened onto create() in some Hermes
paths.

**Harness control.** Put only `chat_template_kwargs` in YAML extra_body.
Sampling for Qwen lives in the custom provider profile (`top_k` /
`repetition_penalty` in `extra_body`).

## 5. Desktop `reasoning_effort: high` → HTTP 400

SGLang Qwen3.8-Flash-Next accepts `xhigh` / `medium` / `low`. Clamp
Hermes Desktop “High” → `xhigh`.

## Reproduction notes

- Minimal single-turn probes with thinking + one tool often **do not**
  trigger #36537. Long agent sessions with a full tool list do.
- Thinking-only runaways show up on ordinary follow-ups (“where can you
  add unique value?”) when the tool schema is still attached.
- Copy collapse is easiest on high-energy long-form with tools present.
- New chat after a `!!!!!` or emoji thread. Do not continue poisoned history.

## What this repo will not claim

MTP/NEXTN “64 tok/s” and 1M YaRN KV pools are **serving** results from
dual-Spark recipes. They are not an assistant-quality certificate. Needle
evals at 256k with thinking off still hit the token-0 loop in public
write-ups. Native context here is 262,144 unless you opt into YaRN yourself.
