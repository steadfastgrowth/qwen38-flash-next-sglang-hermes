from types import SimpleNamespace

from agent.qwen_xml_tool_calls import (
    extract_qwen_xml_tool_calls,
    promote_qwen_xml_tool_calls,
)


def test_function_xml_with_parameters():
    text = (
        "I'll run that.\n"
        "<tool_call>\n"
        "<function=shell_probe>\n"
        "<parameter=command>echo parser-ok</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
    )
    calls, cleaned, _ = extract_qwen_xml_tool_calls(text, "")
    assert len(calls) == 1
    assert calls[0].function.name == "shell_probe"
    assert "echo parser-ok" in calls[0].function.arguments
    assert "<tool_call>" not in cleaned
    assert "I'll run that." in cleaned


def test_json_inside_tool_call():
    text = '<tool_call>\n{"name": "read_file", "arguments": {"path": "/tmp/a"}}\n</tool_call>'
    calls, cleaned, _ = extract_qwen_xml_tool_calls(text, "")
    assert len(calls) == 1
    assert calls[0].function.name == "read_file"
    assert "/tmp/a" in calls[0].function.arguments
    assert cleaned == ""


def test_promote_only_for_qwen38():
    msg = SimpleNamespace(
        content="<tool_call><function=x><parameter=a>1</parameter></function></tool_call>",
        tool_calls=None,
        reasoning_content=None,
    )
    other = SimpleNamespace(model="deepseek-v4-flash-0731")
    assert promote_qwen_xml_tool_calls(other, msg) is False
    qwen = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4")
    assert promote_qwen_xml_tool_calls(qwen, msg) is True
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].function.name == "x"


def test_harvest_from_reasoning_when_content_empty():
    msg = SimpleNamespace(
        content="",
        tool_calls=None,
        reasoning_content=(
            "Need the tool.\n<tool_call><function=web_search>"
            "<parameter=query>glm</parameter></function></tool_call>"
        ),
    )
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4")
    assert promote_qwen_xml_tool_calls(agent, msg) is True
    assert msg.tool_calls[0].function.name == "web_search"
    assert "glm" in msg.tool_calls[0].function.arguments


def test_harvest_from_streamed_reasoning():
    msg = SimpleNamespace(content="", tool_calls=None, reasoning_content=None)
    agent = SimpleNamespace(
        model="Qwen3.8-Flash-Next-NVFP4",
        _current_streamed_reasoning=(
            "<tool_call><function=read_file>"
            "<parameter=path>/tmp/x</parameter></function></tool_call>"
        ),
    )
    assert promote_qwen_xml_tool_calls(agent, msg) is True
    assert msg.tool_calls[0].function.name == "read_file"


def test_synthesize_read_from_user_when_think_only():
    from agent.qwen_xml_tool_calls import synthesize_qwen_read_from_user

    msg = SimpleNamespace(content="", tool_calls=None)
    agent = SimpleNamespace(model="Qwen3.8-Flash-Next-NVFP4")
    assert synthesize_qwen_read_from_user(
        agent, msg, "Read ~/.hermes/config.yaml and tell me max_tokens."
    )
    assert msg.tool_calls[0].function.name == "read_file"
    assert "~/.hermes/config.yaml" in msg.tool_calls[0].function.arguments
    filled = SimpleNamespace(content="The model is Qwen.", tool_calls=None)
    assert not synthesize_qwen_read_from_user(
        agent, filled, "Read ~/.hermes/config.yaml"
    )
