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

| Check | Result |
|---|---|
| Thinking **on** + OpenAI `tools` | No token-0 `!!!!!` (parser `hermes` + XML harvest) |
| Chat / copy prompt (no act verbs) | Tools omitted on the wire (~30k → ~9k prompt tokens) |
| Copy spiral (`!!!` / emoji / “clean version follows”) | Stream abort; clean prefix kept; one continue |
| Reasoning runaway **or** short think with no answer | No “think again” loop; one no-think **answer pass** |
| Mid-sentence `stop` | Continue once from the last words |
| Native context | 262,144 (YaRN 1M is **not** part of this harness) |

Thinking stays **on** as the default. The answer pass is only used after
thinking has already failed that turn.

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
--preferred-sampling-params '{"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1.12}'
```

Leave NEXTN/MTP off until spec accept-rate is non-zero on **your** pair
(`SPEC_STEPS=0` in `.env.example`).

OpenAI-compatible client card: [`models.yml`](models.yml).

## Hermes modules

| File | Role |
|---|---|
| [`hermes/agent/qwen_xml_tool_calls.py`](hermes/agent/qwen_xml_tool_calls.py) | Native `<tool_call>` XML → structured `tool_calls` |
| [`hermes/agent/qwen_flash_next.py`](hermes/agent/qwen_flash_next.py) | Default: omit tools. Act-turn: keep tools. Answer pass if think produced no text. Finish-continue if cut mid-sentence |
| [`hermes/agent/qwen_collapse.py`](hermes/agent/qwen_collapse.py) | Copy/emoji detector + reasoning length cap |

Hook splice (conversation loop, stream abort, turn resets): [`HOOKS.md`](HOOKS.md).

`top_k` / `repetition_penalty` must go in `extra_body`, not
`Completions.create()` kwargs. Desktop `reasoning_effort: high` must clamp
to `xhigh`.

## Known quirks

Read [`KNOWN-ISSUES.md`](KNOWN-ISSUES.md) before filing a bug. Short version:

- No day-0 SGLang flag gives thinking **and** native `message.tool_calls`.
  This harness harvests XML instead of disabling thinking.
- Tools are **off unless** the prompt looks like an act (read/search/run/files/URLs/“real context”) or the thread already used tools. Vague “can you check” may miss and skip tools — say “read” / “search” / a path.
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
