# Qwen3.8-Flash-Next on SGLang + Hermes (day-0 assistant harness)

Drop-in Hermes modules and SGLang flags so **Qwen3.8-Flash-Next** can run as
a local assistant **with thinking on**.

This is not a new quant, not a model fork, and not a full Hermes distribution.
It is the request-shape + parser work that the public dual-Spark recipes skip.

## The problem

Qwen3.8-Flash-Next (`qwen4_exp`, e.g. `RadixArk/Qwen3.8-Flash-Next-NVFP4`) is
meant to think, call tools, and write. On day-0 **SGLang** the public Spark
recipes do one of:

- turn **thinking off** when OpenAI `tools` are present, or
- keep `--tool-call-parser qwen3_coder` and hit
  [sglang#36537](https://github.com/sgl-project/sglang/issues/36537)
  (token id 0 → endless `!!!!!`).

Even with thinking on and the coder parser off, a Hermes-style client that
sends a huge tool schema every turn will:

1. Plan in `<think>` and `stop` without emitting a tool call or an answer.
2. Spend the entire `max_tokens` budget in reasoning (thousands of tokens,
   zero visible content). Hermes then “prefills” and asks it to **think
   again**.
3. Start a real long-form answer, then spiral into `!!!` / emoji /
   “wait sorry / clean version follows”.

The same weights, thinking on, **no tools on the wire**, write a clean
long pitch. The 30k-token tool dump is the landmine, not the NVFP4 checkpoint.

There is still **no day-0 SGLang flag** that gives thinking **and** native
structured `tool_calls` together. This repo keeps thinking on and harvests
the model’s native XML instead.

## What you get

| Piece | What it does |
|---|---|
| `TOOL_CALL_PARSER=hermes` (not `qwen3_coder` / not `auto`) | Avoids sglang#36537 |
| `hermes/agent/qwen_xml_tool_calls.py` | Lifts `<tool_call><function=…>` (or JSON in `<tool_call>`) into Hermes `tool_calls` |
| `hermes/agent/qwen_flash_next.py` | **Write turns omit tools.** Agent turns still get tools. After a reasoning runaway, one **answer pass** with `enable_thinking: false` for that request only |
| `hermes/agent/qwen_collapse.py` | Detects copy/emoji spirals and ~4k-char thinking runaways; salvage a clean prefix and continue once |
| Sampling | temp **0.6**, presence **0**, repetition **1.12**. Instruct-style presence 1.5 clips mid-sentence; zero repetition lets `!!!` run |

Thinking stays **on** as the product default. The one-shot answer pass is only
used after thinking has already failed.

## Not in scope

- Enabling 1M YaRN or NVFP4 KV (those are serving/memory experiments).
- Making `qwen3_coder` + thinking work (upstream).
- A different quant. NVFP4 is the intended Spark checkpoint.
- Dual-serving another model on the same GB10 pair.

## SGLang

See [`sglang/server.env.example`](sglang/server.env.example).

Minimum:

```text
--tool-call-parser hermes
--reasoning-parser auto
--strip-thinking-cache
--sampling-backend pytorch
--disable-cuda-graph-padding
--preferred-sampling-params '{"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":0,"frequency_penalty":0,"repetition_penalty":1.12}'
```

Do **not** use `auto` for the tool parser: the chat template still selects
`qwen3_coder`.

## Hermes

1. Copy `hermes/agent/*.py` → `~/.hermes/hermes-agent/agent/`
2. Copy `hermes/tests/*.py` → `~/.hermes/hermes-agent/tests/agent/`
3. Splice the hooks in [`hermes/HOOKS.md`](hermes/HOOKS.md)
4. Restart `hermes-serve`
5. New chat. Do not continue a thread that already contains `!!!!!` or emoji soup.

```bash
cd ~/.hermes/hermes-agent
python3 -m pytest tests/agent/test_qwen_xml_tool_calls.py \
                  tests/agent/test_qwen_collapse.py \
                  tests/agent/test_qwen_flash_next.py -q
```

(If you have no pytest: `python3 -c "import tests.agent.test_qwen_collapse"` after putting
`hermes-agent` on `PYTHONPATH`.)

## Upstream

- [sgl-project/sglang#36537](https://github.com/sgl-project/sglang/issues/36537) — thinking + `qwen3_coder` + OpenAI tools → token 0
- Public dual-Spark recipes document the same loop and work around it by **disabling thinking** on tool turns. This repo does not.

## License

MIT. No warranty. Day-0 stack; expect to rebase hooks when Hermes moves.
