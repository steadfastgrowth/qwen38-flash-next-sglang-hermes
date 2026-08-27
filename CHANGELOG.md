# Changelog

All notable changes to this assistant harness.

## [0.3.0] — 2026-08-27

### Changed

- Act-turns send a **trimmed** tool allowlist, not the full Hermes dump.
  Thinking is **off for that request only** (`apply_qwen_tool_turn_no_think`).
  Chat/write still thinks.
- Sampling: temp 0.7, presence 0, repetition 1.0 (official thinking sample,
  under the temp-1.0 residual loop ceiling).
- Client: `max_tokens` 32768 so hidden reasoning cannot eat a 4096 cap.

### Added

- Harvest `<tool_call>` XML from streamed reasoning as well as content.
- If the model only *narrates* “I’ll read `~/path`”, synthesize a
  `read_file` tool call from the user prompt.
- Think-only recovery treats streamed CoT as structured even when
  `reasoning_content` never lands on the message object.
- Docs: Hermes Desktop `dashboard.ws_orphan_reap_grace_s` (20s default
  reaps the thread → blank follow-up).

### Verified

- Same session: long write → follow-up compress → `read_file` → another
  `read_file`. No token-0 loop.

## [0.2.0] — 2026-08-27

### Changed

- Tool dump is **off by default** on Qwen. Tools are sent only when the
  user asked to act (read/search/run/files/…) or the thread already has
  tool calls. Chat follow-ups no longer attach ~30k tokens of schemas.
- Thinking-only recovery: any Qwen think-with-no-content goes to the
  no-think **answer pass**. Do not ask it to think again (that loop is
  what blanked follow-ups).

### Added

- Mid-sentence early EOS: if a long reply ends on a letter, continue
  once from the last words (`schedule_qwen_finish_continue`).

## [0.1.0] — 2026-08-27

### Added

- Hermes drop-in `qwen_xml_tool_calls.py` — harvest native
  `<tool_call><function=…>` / JSON-in-`<tool_call>` while SGLang uses
  `--tool-call-parser hermes` (avoids sglang#36537 token-0 `!!!!!`).
- `qwen_flash_next.py` — omit OpenAI `tools` on write-only turns; keep
  them on agent turns. One-shot **answer pass** (`enable_thinking: false`
  for that request only) after a reasoning runaway.
- `qwen_collapse.py` — detect copy/emoji spirals and ~4k-char thinking
  runaways; salvage a clean prefix and continue once.
- Stream abort on visible collapse **and** on reasoning soup (Hermes
  `_interrupt_requested` so SGLang stops generating).
- Sampling profile for thinking-on agents: temp 0.6, presence 0,
  repetition 1.12 (`top_k` / `repetition_penalty` in `extra_body`).
- `.env.example`, `HOOKS.md`, `models.yml`, `install.sh`, unit evals,
  GitHub Actions.

### Notes

- Thinking stays on as the product default. Public dual-Spark recipes
  still document “disable thinking on tool turns” as the loop workaround.
- This repo does not ship a 2-node launcher, weights, or YaRN/NVFP4-KV
  experiments. Compose with those serving recipes.
