from types import SimpleNamespace

from agent.qwen_flash_next import (
    apply_qwen_answer_pass,
    is_qwen_write_turn,
    qwen_tools_for_api,
    schedule_qwen_answer_pass,
    schedule_qwen_collapse_continue,
)


def test_sales_pitch_is_write_turn():
    assert is_qwen_write_turn(
        "pitch the product as if a famous copywriter was doing it"
    )
    assert is_qwen_write_turn("write a punchy sales pitch for the product")
    assert is_qwen_write_turn("give me the copy")
    assert is_qwen_write_turn("draft a sales letter")


def test_real_context_keeps_tools():
    assert not is_qwen_write_turn(
        "give me something twice as long with real context on the business"
    )
    assert not is_qwen_write_turn("read the vault note and pitch it")
    assert not is_qwen_write_turn("look at ~/work/notes and summarize")


def test_non_write_keeps_tools():
    assert not is_qwen_write_turn("what is the gospel?")
    assert not is_qwen_write_turn("are you working okay?")
    assert not is_qwen_write_turn("fix the bug in start.sh")
    assert not is_qwen_write_turn("copy this file to /tmp")
    assert not is_qwen_write_turn("write a function that parses the XML")


def test_qwen_tools_for_api_omits_on_write():
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    out = qwen_tools_for_api(
        agent, [], "pitch the product as if a famous copywriter was doing it", tools
    )
    assert out == []
    assert agent._qwen_omit_tools is True


def test_qwen_tools_for_api_keeps_on_act_and_history():
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    tools = [{"type": "function"}]
    assert qwen_tools_for_api(agent, [], "what is the gospel?", tools) is tools
    hist = [{"role": "assistant", "tool_calls": [{"id": "1"}]}]
    agent2 = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    assert (
        qwen_tools_for_api(
            agent2, hist, "pitch the product as if a famous copywriter was doing it", tools
        )
        is tools
    )


def test_non_qwen_unaffected():
    agent = SimpleNamespace(model="deepseek-v4-flash-0731", _qwen_omit_tools=False)
    tools = [{"type": "function"}]
    assert (
        qwen_tools_for_api(
            agent, [], "pitch the product as if a famous copywriter was doing it", tools
        )
        is tools
    )


def test_answer_pass_disables_thinking_once():
    agent = SimpleNamespace(_qwen_answer_pass=True)
    kwargs = {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    apply_qwen_answer_pass(agent, kwargs)
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert agent._qwen_answer_pass is False
    apply_qwen_answer_pass(agent, kwargs)  # second call is a no-op


def test_schedule_answer_pass_once():
    agent = SimpleNamespace(_qwen_answer_pass_used=False)
    msgs = []

    def append_message(messages, msg):
        messages.append(msg)

    assert schedule_qwen_answer_pass(agent, msgs, append_message)
    assert agent._qwen_answer_pass is True
    assert not schedule_qwen_answer_pass(agent, msgs, append_message)


def test_schedule_continue_once():
    agent = SimpleNamespace(
        _qwen_collapse_continues=0,
        _qwen_omit_tools=False,
        session_id="x",
    )
    msgs = []
    appended = []

    def append_message(messages, msg):
        messages.append(msg)
        appended.append(msg)

    assert schedule_qwen_collapse_continue(agent, msgs, append_message, "prefix")
    assert agent._qwen_omit_tools is True
    assert agent._qwen_collapse_restart is True
    assert agent._qwen_collapse_kept == "prefix"
    assert len(appended) == 2
    assert not schedule_qwen_collapse_continue(agent, msgs, append_message, "more")
