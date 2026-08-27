from types import SimpleNamespace

from agent.qwen_flash_next import (
    apply_qwen_answer_pass,
    apply_qwen_tool_turn_no_think,
    is_qwen_write_turn,
    looks_like_truncated_answer,
    qwen_tools_for_api,
    schedule_qwen_answer_pass,
    schedule_qwen_collapse_continue,
    schedule_qwen_finish_continue,
)


def test_hormozi_pitch_is_write_turn():
    assert is_qwen_write_turn(
        "pitch the product as if alex hormozi was doing it"
    )
    assert is_qwen_write_turn("write a Hormozi-style pitch for a SaaS product")
    assert is_qwen_write_turn("give me the copy")
    assert is_qwen_write_turn("draft a sales letter")


def test_real_context_keeps_tools():
    assert not is_qwen_write_turn(
        "give me something twice as long with real context on the business"
    )
    assert not is_qwen_write_turn("read the Command Center note and pitch it")
    assert not is_qwen_write_turn("look at ~/work/john_nasb and summarize")


def test_non_write_keeps_tools():
    assert not is_qwen_write_turn("what is the gospel?")
    assert not is_qwen_write_turn("are you working okay?")
    assert not is_qwen_write_turn("fix the bug in start.sh")
    assert not is_qwen_write_turn("copy this file to /tmp")
    assert not is_qwen_write_turn("write a function that parses the XML")


def test_qwen_tools_for_api_omits_on_chat_and_write():
    tools = [{"type": "function", "function": {"name": "read_file"}}]
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    out = qwen_tools_for_api(
        agent, [], "pitch the product as if alex hormozi was doing it", tools
    )
    assert out == []
    agent2 = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    assert qwen_tools_for_api(agent2, [], "where can you add unique value?", tools) == []
    agent3 = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    assert qwen_tools_for_api(agent3, [], "what is the gospel?", tools) == []


def test_qwen_tools_for_api_keeps_on_act_and_history():
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=False)
    tools = [
        {"type": "function", "function": {"name": "read_file"}},
        {"type": "function", "function": {"name": "some_huge_plugin_tool"}},
    ]
    out = qwen_tools_for_api(agent, [], "fix the bug in start.sh", tools)
    assert [t["function"]["name"] for t in out] == ["read_file"]
    hist = [{"role": "assistant", "tool_calls": [{"id": "1"}]}]
    agent2 = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4", _qwen_omit_tools=True)
    out2 = qwen_tools_for_api(
        agent2, hist, "Read ~/.hermes/config.yaml", tools
    )
    assert [t["function"]["name"] for t in out2] == ["read_file"]


def test_truncated_answer_detector():
    assert looks_like_truncated_answer(
        "That timezone gap compounds into real throughput over time — "
        "worth quantifying against current turnaround times once volume "
        "grows enough to measure it cleanly rather than now during "
        "pre-revenue buildout., so morning briefings arrive *done*, "
        "not queued behind your"
    )
    assert not looks_like_truncated_answer("No.")
    assert not looks_like_truncated_answer("That is the whole point.")


def test_non_qwen_unaffected():
    agent = SimpleNamespace(model="deepseek-v4-flash-0731", _qwen_omit_tools=False)
    tools = [{"type": "function"}]
    assert (
        qwen_tools_for_api(
            agent, [], "pitch the product as if alex hormozi was doing it", tools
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


def test_act_turn_disables_thinking_when_tools_on_wire():
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4")
    kwargs = {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    apply_qwen_tool_turn_no_think(agent, kwargs, [])
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True
    apply_qwen_tool_turn_no_think(
        agent, kwargs, [{"type": "function", "function": {"name": "read_file"}}]
    )
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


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
