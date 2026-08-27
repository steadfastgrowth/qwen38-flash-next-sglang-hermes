# Hermes hook points

`./install.sh` copies `hermes/agent/*.py` into `$HERMES_AGENT_ROOT/agent`
(default `~/.hermes/hermes-agent`). Optional: `./install.sh --with-tests`.
Then splice the following into the matching Hermes files. Line numbers drift;
search for the nearby comments.

Thinking stays **on**. Tools stay available for agent turns.

## 1. `agent/conversation_loop.py`

### Harvest native `<tool_call>` XML (before `if assistant_message.tool_calls:`)

```python
            try:
                from agent.qwen_xml_tool_calls import (
                    promote_qwen_xml_tool_calls,
                    synthesize_qwen_read_from_user,
                )
                promote_qwen_xml_tool_calls(agent, assistant_message)
                synthesize_qwen_read_from_user(
                    agent, assistant_message, user_message
                )
            except Exception:
                logger.exception("Qwen XML tool-call harvest failed")
```

### Omit tools unless the turn needs them (where `tools_for_api = agent.tools`)

Default is **no tools**. Act-turns get a **trimmed allowlist**
(`read_file`, `search_files`, `terminal`, …), not the full dump.

```python
        tools_for_api = agent.tools
        try:
            from agent.qwen_flash_next import qwen_tools_for_api
            tools_for_api = qwen_tools_for_api(
                agent, messages, user_message, tools_for_api
            )
        except Exception:
            logger.exception("Qwen tools-omit policy failed")
```

### Think-off on act-turns + one-shot answer pass (after `_build_api_kwargs`)

```python
                try:
                    from agent.qwen_flash_next import (
                        apply_qwen_answer_pass,
                        apply_qwen_tool_turn_no_think,
                    )
                    apply_qwen_tool_turn_no_think(agent, api_kwargs, tools_for_api)
                    apply_qwen_answer_pass(agent, api_kwargs)
                except Exception:
                    logger.exception("Qwen answer-pass kwargs failed")
```

### InterruptedError: reasoning runaway, then copy collapse

On `except InterruptedError:`, **before** treating it as a user stop:

1. If `agent._qwen_reasoning_abort`: `schedule_qwen_answer_pass(...)` and
   restart the outer loop (`agent._qwen_collapse_restart = True`).
2. Elif `agent._qwen_collapse_abort`: salvage prefix via
   `clean_prefix_before_collapse`, then `schedule_qwen_collapse_continue`
   (one continue). If a second spiral, keep the prefix and stop.

After the API retry loop:

```python
        if getattr(agent, "_qwen_collapse_restart", False):
            agent._qwen_collapse_restart = False
            continue
        if getattr(agent, "_qwen_collapse_done", False):
            _turn_exit_reason = "qwen_collapse_salvage"
            break
```

### Thinking-only prefill

If Qwen produced reasoning and **no** content: always
`schedule_qwen_answer_pass` (do **not** ask it to think again). Treat
`agent._current_streamed_reasoning` as structured even when
`reasoning_content` never lands on the message. Short follow-ups fail
this way even when CoT is under the length cap.

### Finished soup (`finish_reason=stop` but content is collapsed)

Same salvage + one continue as the stream abort path.

### Mid-sentence cut (`finish_reason=stop`, last char is a letter)

`looks_like_truncated_answer` + `schedule_qwen_finish_continue` once.

## 2. `run_agent.py` (AIAgent)

Add `_maybe_abort_qwen_collapse` and `_maybe_abort_qwen_reasoning` (see
this repo's live copies in your tree, or the methods in the commit that
added them).

- After recording a visible stream delta: `_maybe_abort_qwen_collapse()`.
- In `_fire_reasoning_delta`: accumulate `_current_streamed_reasoning`
  and `_maybe_abort_qwen_reasoning()`.
- Both set `_interrupt_requested = True` so SGLang stops generating.
- Clear `_current_streamed_reasoning` wherever you clear
  `_current_streamed_assistant_text`.

## 3. `agent/turn_context.py` (start of each turn)

Reset:

```python
    agent._qwen_collapse_retries = 0
    agent._qwen_collapse_abort = False
    agent._qwen_collapse_restart = False
    agent._qwen_collapse_done = False
    agent._qwen_collapse_salvage = None
    agent._qwen_collapse_continues = 0
    agent._qwen_collapse_kept = None
    agent._qwen_omit_tools = False
    agent._qwen_answer_pass = False
    agent._qwen_answer_pass_used = False
    agent._qwen_reasoning_abort = False
    agent._current_streamed_reasoning = ""
```

## 4. Custom provider sampling

Qwen3.8-Flash-Next only. `top_k` / `repetition_penalty` belong in
`extra_body`, not `Completions.create()` kwargs (that 400s).

```python
            top_level["temperature"] = 0.7
            top_level["top_p"] = 0.95
            top_level["presence_penalty"] = 0
            top_level["frequency_penalty"] = 0
            extra_body["top_k"] = 20
            extra_body["repetition_penalty"] = 1.0
```

Do **not** put `top_k` in YAML `extra_body` if your Hermes flatten path
forwards extra_body keys as create() kwargs.

Clamp Desktop `reasoning_effort: high` to `xhigh` (SGLang 400s otherwise).

## 5. `config.yaml` (client)

```yaml
model:
  extra_body:
    chat_template_kwargs:
      enable_thinking: true
      preserve_thinking: false
```

Keep sampling in the provider profile, not duplicated as create() kwargs.

```yaml
model:
  max_tokens: 32768   # thinking is counted; 4096 blanks follow-ups
```

Desktop WS: default 20s orphan reap ends the thread (follow-up looks like a
new empty chat). Set `dashboard.ws_orphan_reap_grace_s: 3600` (or `0` to
park forever). Requires a Hermes restart.
