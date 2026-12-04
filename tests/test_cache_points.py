"""Prompt cache points: the CACHE_BREAK marker per backend.

All fakes, no network. Anthropic-shaped requests get text blocks with cache
points; every other backend gets the markers removed; an unmarked prompt is
sent exactly as before.
"""

import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import llm_backends
from llm_backends import codex_interface as codex_mod
from llm_backends import multi_provider_llm
from llm_backends.cache import CACHE_BREAK, anthropic_content, strip_cache_breaks
from llm_backends.claude_cli_interface import ClaudeCliInterface
from llm_backends.codex_interface import CodexInterface
from llm_backends.gemini_cli_interface import GeminiCliInterface
from llm_backends.multi_provider_llm import send_prompt

from test_registry_and_dispatch import _CapturingAnthropicClient, _CapturingChatClient

B = CACHE_BREAK
# Fixed part, three paragraphs so far, then this call's own instruction.
MARKED = f"brief{B}para 1{B}para 2{B}para 3{B}write paragraph 4"


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    monkeypatch.setattr(multi_provider_llm, "_openrouter_client", None)
    monkeypatch.setattr(multi_provider_llm, "_anthropic_client", None)
    monkeypatch.setattr(multi_provider_llm, "_openai_client", None, raising=False)
    yield


def test_marker_is_exported_and_private_use():
    assert llm_backends.CACHE_BREAK == CACHE_BREAK
    assert 0xE000 <= ord(CACHE_BREAK) <= 0xF8FF
    assert llm_backends.__version__ == "0.3.0"


def test_unmarked_text_is_untouched():
    assert anthropic_content("plain prompt") == "plain prompt"
    assert strip_cache_breaks("plain prompt") == "plain prompt"


def test_anthropic_blocks_cache_the_fixed_part_and_everything_so_far():
    blocks = anthropic_content(MARKED)
    assert [b["text"] for b in blocks] == ["brief", "para 1", "para 2", "para 3",
                                          "write paragraph 4"]
    cached = [b["text"] for b in blocks if "cache_control" in b]
    assert cached == ["brief", "para 3"]
    assert all(b["cache_control"] == {"type": "ephemeral"}
               for b in blocks if "cache_control" in b)


def test_anthropic_blocks_skip_empty_pieces_and_cap_at_two_points():
    blocks = anthropic_content(f"{B}brief{B}{B}tail")
    assert [b["text"] for b in blocks] == ["brief", "tail"]
    assert [b["text"] for b in blocks if "cache_control" in b] == ["brief"]
    many = anthropic_content(B.join(f"p{i}" for i in range(30)))
    assert sum("cache_control" in b for b in many) == 2


def test_direct_anthropic_sends_blocks(monkeypatch):
    client = _CapturingAnthropicClient()
    monkeypatch.setattr(multi_provider_llm, "_get_anthropic_client", lambda: client)
    send_prompt(MARKED, model="claude-opus-4-8")
    content = client.captured["messages"][0]["content"]
    assert isinstance(content, list) and len(content) == 5


def test_direct_anthropic_unmarked_is_a_plain_string(monkeypatch):
    client = _CapturingAnthropicClient()
    monkeypatch.setattr(multi_provider_llm, "_get_anthropic_client", lambda: client)
    send_prompt("hello", model="claude-opus-4-8")
    assert client.captured["messages"] == [{"role": "user", "content": "hello"}]


def test_openrouter_anthropic_model_gets_blocks(monkeypatch):
    client = _CapturingChatClient()
    monkeypatch.setattr(multi_provider_llm, "_get_openrouter_client", lambda: client)
    send_prompt(MARKED, model="openrouter:anthropic/claude-opus-5.5")
    content = client.captured["messages"][-1]["content"]
    assert isinstance(content, list)
    assert [b["text"] for b in content if "cache_control" in b] == ["brief", "para 3"]


def test_openrouter_other_model_gets_markers_removed(monkeypatch):
    client = _CapturingChatClient()
    monkeypatch.setattr(multi_provider_llm, "_get_openrouter_client", lambda: client)
    send_prompt(MARKED, model="openrouter:deepseek/deepseek-chat")
    content = client.captured["messages"][-1]["content"]
    assert content == "briefpara 1para 2para 3write paragraph 4"


def test_openai_gets_markers_removed(monkeypatch):
    client = _CapturingChatClient()
    monkeypatch.setattr(multi_provider_llm, "_get_openai_client", lambda: client)
    send_prompt(MARKED, model="gpt-5.5")
    assert CACHE_BREAK not in client.captured["messages"][-1]["content"]


def _patch_run(monkeypatch, stdout):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        seen["input"] = kw.get("input")
        if "--output-last-message" in cmd:
            path = cmd[cmd.index("--output-last-message") + 1]
            with open(path, "w", encoding="utf-8") as f:
                f.write("ok")
        return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(shutil, "which", lambda b: f"/usr/bin/{b}")
    return seen


@pytest.mark.parametrize("make,stdout", [
    (ClaudeCliInterface, '{"result": "ok"}'),
    (GeminiCliInterface, "ok"),
    (CodexInterface, ""),
])
def test_cli_agents_never_see_a_marker(monkeypatch, make, stdout):
    monkeypatch.setattr(codex_mod, "_userns_prefix_cache", [])
    seen = _patch_run(monkeypatch, stdout)
    make().generate(MARKED)
    sent = " ".join(map(str, seen["cmd"])) + str(seen["input"] or "")
    assert CACHE_BREAK not in sent
    assert "para 3" in sent
