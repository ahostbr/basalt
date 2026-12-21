"""The Nemotron-H dialect on the release's chat template: the prompt it renders and what the server reads back."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import dialect_for
from serve.models.nemotronh import Nemotronh
from serve.service import Service
from serve.util.text import ByteTokenizer

SOURCE = (Path(__file__).resolve().parent / "fixtures/nemotronh_chat_template.jinja").read_text(encoding="utf-8")

WEATHER_FN = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                   "required": ["city"]},
}
CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"


class Tokens(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>", "</s>"]
    ALWAYS = ("<think>", "</think>")


class NemotronhRendererTest(unittest.TestCase):
    def setUp(self):
        self.dialect = Nemotronh()
        self.template = self.dialect.template(SOURCE)
        self.msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]

    def test_architecture_picks_the_dialect(self):
        self.assertIsInstance(dialect_for("nemotronh"), Nemotronh)

    def test_generation_prompt_opens_or_empties_the_thinking(self):
        on = self.template.render(self.msgs)
        off = self.template.render(self.msgs, enable_thinking=False)
        self.assertEqual(on, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                             "<|im_start|>assistant\n<think>")
        self.assertEqual(off, on + "</think>")

    def test_an_effort_level_is_the_thinking_switch_alone(self):
        kwargs = self.dialect.template_kwargs({"reasoning_effort": "high"})
        self.assertEqual(kwargs, {})
        self.assertEqual(self.dialect.template_kwargs({"enable_thinking": False}), {"enable_thinking": False})

    def test_preserve_reasoning_is_the_templates_truncate_switch(self):
        history = [{"role": "user", "content": "a"},
                   {"role": "assistant", "content": "b", "reasoning_content": "pondering"},
                   {"role": "user", "content": "c"}]
        kept = self.template.render(history, **self.dialect.template_kwargs({"preserve_reasoning": True}))
        cut = self.template.render(history, **self.dialect.template_kwargs({"preserve_reasoning": False}))
        self.assertIn("<think>pondering</think>b", kept)
        self.assertNotIn("pondering", cut)
        self.assertIn("<think></think>b", cut)

    def test_tools_and_a_call_in_the_history(self):
        history = [{"role": "user", "content": "Weather in Paris?"},
                   {"role": "assistant", "content": "",
                    "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                   {"role": "tool", "content": "20C sunny"}]
        prompt = self.template.render(history, tools=[WEATHER_FN])
        self.assertIn("<tools>\n<function>\n<name>get_weather</name>", prompt)
        self.assertIn("<think></think>\n" + CALL, prompt)
        self.assertIn("<|im_start|>tool\n<tool_response>\n20C sunny\n</tool_response>\n<|im_end|>", prompt)


class NemotronhHttpTest(unittest.TestCase):
    def chat(self, reply: str, body: dict) -> dict:
        tok = Tokens()
        dialect = Nemotronh()
        svc = Service(MockEngine(tok, reply, max_context=8192), tok, dialect.template(SOURCE), model_name="cascade",
                      dialect=dialect, grammar=True)
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("POST", "/v1/chat/completions", json.dumps({"model": "cascade", **body}),
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            out = json.loads(r.read())
            c.close()
            self.assertEqual(r.status, 200, out)
            return out["choices"][0]
        finally:
            svc.stop()
            httpd.shutdown()
            httpd.server_close()

    def test_thinking_then_the_answer(self):
        msg = self.chat("pondering</think>Paris is sunny.", {"messages": [{"role": "user", "content": "hi"}]})["message"]
        self.assertEqual(msg["reasoning_content"], "pondering")
        self.assertEqual(msg["content"], "Paris is sunny.")

    def test_thinking_off(self):
        msg = self.chat("Paris is sunny.", {"messages": [{"role": "user", "content": "hi"}],
                                            "enable_thinking": False})["message"]
        self.assertEqual(msg["content"], "Paris is sunny.")
        self.assertFalse(msg.get("reasoning_content"))

    def test_a_tool_call(self):
        choice = self.chat("</think>" + CALL, {"messages": [{"role": "user", "content": "Weather in Paris?"}],
                                               "tools": [{"type": "function", "function": WEATHER_FN}]})
        call = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(call["name"], "get_weather")
        self.assertEqual(json.loads(call["arguments"]), {"city": "Paris"})
        self.assertEqual(choice["finish_reason"], "tool_calls")


if __name__ == "__main__":
    unittest.main()
