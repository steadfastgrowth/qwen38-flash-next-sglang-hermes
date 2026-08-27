# Qwen3.8-Flash-Next — thinking-on assistant harness (SGLang + Hermes)

Day-0 **client/server request-shape** for
[RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4)
on **SGLang**, so a Hermes-style agent can **keep thinking on**.

This is not a new quant, not a model fork, and not a 2-node Spark launcher.
Serving recipes already exist
([MiaAI-Lab dual-Spark](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks)).
They get the model **up**. This repo is the part those READMEs leave as
“turn thinking off when you send tools.”

> Snapshot of a harness that ran on 2× DGX Spark (GB10 / SM121), SGLang TP=2,
> native 262k, thinking **on**. Numbers below are on-box, not estimates.

## Live result

Verified on 2× DGX Spark, SGLang TP=2, Hermes Desktop, native 262k:

| Check | Result |
|---|---|
| Long write (thinking **on**, no tools) | Full piece, `finish=stop` |
| Follow-up in the **same** session | Condensed from the prior answer, not a new thread |
| Act turn (`read` a path) | `read_file` actually ran; answer from the file |
| Second act in the same session | Another `read_file`, one-sentence answer |
| Token-0 `!!!!!` | None (parser `hermes`, never `qwen3_coder`) |
| Native context | 262,144 (YaRN 1M is **not** part of this harness) |

Thinking stays **on** for chat/write. **Tool-carrying requests disable
thinking for that call only** (the only SGLang path that emits native
`<tool_call>` XML). Chat default is unchanged.

## What changed in 0.3

Day-0 “keep thinking on *and* send the full Hermes tool dump” still
does not work. The model **narrates** “I should call `read_file`” and
never emits XML. A one-tool curl with `enable_thinking: false` does.

So the harness now:

1. **Omit tools** on chat/write (unchanged).
2. **Trim** act-turn tools to a small allowlist (`read_file`,
   `search_files`, `terminal`, …) — not the ~30k-token dump.
3. **`enable_thinking: false` while those tools are on the wire.**
4. Harvest `<tool_call>` XML from content **and** streamed reasoning.
5. If it still only *says* it will read a path, **synthesize**
   `read_file` from the user prompt.
6. Hermes Desktop: raise `dashboard.ws_orphan_reap_grace_s` (default 20s
   reaps the thread after a Mac/Tailscale blip → follow-up opens a blank
   session). `max_tokens: 32768` so thinking does not eat the cap.

## What makes this model tricky

Qwen3.8-Flash-Next is a new `qwen4_exp` MoE. On SGLang:

1. **`--tool-call-parser qwen3_coder` + thinking + OpenAI `tools`** is
   [sglang#36537](https://github.com/sgl-project/sglang/issues/36537) —
   token id 0, decoded as `!`, until `max_tokens`. `auto` still picks
   `qwen3_coder` from the chat template.
2. **`max_tokens` includes hidden reasoning.** A Hermes tool schema (~30k
   tokens) plus always-think will spend the whole budget in `<think>` and
   emit nothing. The client then prefills and asks it to think again.
3. **Punchy long-form** (sales copy, not code) walks off into `!!!` / emoji
   soup if repetition is 1.0, or dies mid-sentence if presence_penalty is
   in the instruct-style 0.5–1.5 band.

The NVFP4 checkpoint is the intended Spark quant. A different quant does
not remove #36537.

## Quick start

```bash
git clone https://github.com/steadfastgrowth/qwen38-flash-next-sglang-hermes
cd qwen38-flash-next-sglang-hermes
cp .env.example .env          # merge the SGLang flags into your launcher
./install.sh                  # copies hermes/agent/*.py into ~/.hermes/hermes-agent/agent
# then splice HOOKS.md and restart hermes-serve
PYTHONPATH=hermes python3 -m pytest evals -q
# CI: copy evals/ci.github-actions.yml → .github/workflows/ci.yml
```

New chat after install. Do not continue a thread that already contains
`!!!!!` or emoji soup.

## SGLang flags

On top of whatever dual-Spark recipe you already use:

```text
--tool-call-parser hermes
--reasoning-parser auto
--strip-thinking-cache
--sampling-backend pytorch
--disable-cuda-graph-padding
--preferred-sampling-params '{"temperature":0.7,"top_p":0.95,"top_k":20,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1.0}'
```

Leave NEXTN/MTP off until spec accept-rate is non-zero on **your** pair
(`SPEC_STEPS=0` in `.env.example`).

OpenAI-compatible client card: [`models.yml`](models.yml).

## Hermes modules

| File | Role |
|---|---|
| [`hermes/agent/qwen_xml_tool_calls.py`](hermes/agent/qwen_xml_tool_calls.py) | Native `<tool_call>` XML → structured `tool_calls` |
| [`hermes/agent/qwen_flash_next.py`](hermes/agent/qwen_flash_next.py) | Omit tools on chat. Act-turn: trimmed allowlist + think-off for that request. Answer pass / finish-continue |
| [`hermes/agent/qwen_collapse.py`](hermes/agent/qwen_collapse.py) | Copy/emoji detector + reasoning length cap |

Hook splice (conversation loop, stream abort, turn resets): [`HOOKS.md`](HOOKS.md).

`top_k` / `repetition_penalty` must go in `extra_body`, not
`Completions.create()` kwargs. Desktop `reasoning_effort: high` must clamp
to `xhigh`.

## Known quirks

Read [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md) before filing a bug. Short version:

- No day-0 SGLang flag gives thinking **and** native `message.tool_calls`.
  Act-turns think-off for that request and harvest XML (or synthesize
  `read_file` from a path in the prompt).
- Tools are **off unless** the prompt looks like an act (read/search/run/files/URLs/“real context”) or the thread already used tools. Vague “can you check” may miss — say “read” / “search” / a path.
- Hermes Desktop 20s `ws_orphan_reap` will look like “follow-up started a new chat.” Raise the grace (see `HOOKS.md`).
- Salvage-and-continue yields a **usable prefix**, not a guarantee the
  model will finish a 2k-word manifesto.
- 1M context / NVFP4 KV / 64 tok/s MTP are **serving** claims from other
  recipes, not results of this harness.

## Repository layout

```
README.md           # this file
CHANGELOG.md
LICENSE
.env.example        # SGLang + client knobs (no hosts, no tokens)
HOOKS.md            # splice points in Hermes
KNOWN-ISSUES.md     # !!!!! / CoT runaway / copy collapse / 400s
models.yml          # example OpenAI-compat client card
install.sh          # copy drop-in modules into hermes-agent
hermes/agent/       # drop-in .py (same paths as Hermes)
evals/              # unit checks (not a live GPU bench)
evals/ci.github-actions.yml  # copy to .github/workflows/ci.yml
```

## Credits

- [SGLang](https://github.com/sgl-project/sglang) and
  [sglang#36537](https://github.com/sgl-project/sglang/issues/36537)
- Dual-Spark serving:
  [MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks)
  (bring-up, QSA patch, memory math — not this harness)
- [RadixArk](https://huggingface.co/RadixArk) NVFP4 checkpoint

## License

MIT. No warranty. Day-0 stack; rebase hooks when Hermes moves.
