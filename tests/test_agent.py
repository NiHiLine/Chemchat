import json, unittest
from chemchat import agent
from chemchat.options import RenderOptions


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def fake_chat(seq, seen=None):
    def chat(messages, key, model, tools=None):
        if seen is not None:
            seen.append((list(messages), tools))          # 快照：循环还会往 messages 里追加
        return seq.pop(0)
    return chat


class Plan(unittest.TestCase):
    def test_draw_is_terminal_and_cleans_empty_items(self):
        p = {"compounds": [{"name": "water", "label": "水"}, {"name": "", "label": "空"}], "notes": "说明"}
        seq = [{"choices": [{"message": {"content": "", "tool_calls": [call("a", "draw", p)]}}]}]
        out = agent.plan("x", "k", chat_fn=fake_chat(seq))
        self.assertEqual([c["name"] for c in out["plan"]["compounds"]], ["water"])
        self.assertEqual(seq, [])                                   # 提交后不再继续调用模型

    def test_lookup_error_goes_back_to_the_model(self):
        seq = [{"choices": [{"message": {"content": None, "tool_calls": [call("a", "bogus", {})]}}]},
               {"choices": [{"message": {"content": "", "tool_calls": [call("b", "draw", {"compounds": [{"name": "x"}]})]}}]}]
        seen = []
        out = agent.plan("x", "k", chat_fn=fake_chat(seq, seen))
        self.assertEqual(seen[1][0][-1]["role"], "tool")
        self.assertIn("error", seen[1][0][-1]["content"])
        self.assertEqual(out["plan"]["compounds"][0]["name"], "x")

    def test_no_key(self):
        with self.assertRaises(agent.LLMError):
            agent.plan("x", "")

    def test_model_may_answer_without_drawing(self):
        seq = [{"choices": [{"message": {"content": "我没有理解", "tool_calls": None}}]}]
        out = agent.plan("x", "k", chat_fn=fake_chat(seq))
        self.assertIsNone(out["plan"])
        self.assertEqual(out["text"], "我没有理解")


class Prompt(unittest.TestCase):
    """提示词是这个产品行为的一部分：清单会被直接画出来，没有确认环节。"""
    def test_system_prompt_states_the_contract(self):
        s = agent.SYSTEM
        for needle in ("没有任何确认", "顺序", "教科书", "中文", "columns", "show_english=false"):
            self.assertIn(needle, s, needle)

    def test_tools(self):
        names = [t["name"] for t in agent.TOOLS]
        self.assertEqual(len(names), len(set(names)))
        required = {"lookup_compound", "check_smiles", "draw", "format_style", "generate_scope", "lint_chemistry"}
        self.assertTrue(required.issubset(names), f"missing required tools: {required - set(names)}")
        draw_tool = next(t for t in agent.TOOLS if t["name"] == "draw")
        props = draw_tool["input_schema"]["properties"]
        for k in ("preset", "preset_language", "columns", "show_english", "show_formula", "compact_rows", "notes"):
            self.assertIn(k, props)
        self.assertNotIn("native_labels", props)                    # 用户偏好，模型不能改
        self.assertIn("只有用户明确说了才填", props["columns"]["description"])
        json.dumps(agent._tools_openai())


class FromPlan(unittest.TestCase):
    def test_preset_in_textbook_order_with_chinese_names(self):
        cs = agent.compounds_from_plan({"preset": "standard_20", "preset_language": "zh", "compounds": []})
        self.assertEqual(len(cs), 20)
        self.assertEqual([c.display for c in cs[:6]], ["甘氨酸", "丙氨酸", "缬氨酸", "亮氨酸", "异亮氨酸", "脯氨酸"])
        self.assertEqual(cs[-1].display, "组氨酸")
        self.assertEqual(cs[0].query, "glycine")
        self.assertTrue(all(c.sub == "" for c in cs))                # 中文名下面不带缩写（视频里只有中文名）

    def test_english_preset_keeps_abbreviations(self):
        cs = agent.compounds_from_plan({"preset": "standard_20", "preset_language": "en"})
        self.assertEqual((cs[0].display, cs[0].sub), ("Glycine", "Gly · G"))

    def test_preset_then_extra_compounds(self):
        cs = agent.compounds_from_plan({"preset": "standard_20", "compounds": [{"name": "taurine", "label": "牛磺酸"}]})
        self.assertEqual(len(cs), 21)
        self.assertEqual((cs[-1].query, cs[-1].display), ("taurine", "牛磺酸"))

    def test_unknown_preset_is_ignored(self):
        cs = agent.compounds_from_plan({"preset": "bogus", "compounds": [{"name": "water"}]})
        self.assertEqual([c.query for c in cs], ["water"])

    def test_options_whitelist(self):
        base = RenderOptions(native_labels=False)
        o = agent.options_from_plan({"columns": 5, "show_english": False, "native_labels": True, "use_pubchem": False}, base)
        self.assertEqual((o.columns, o.show_english, o.native_labels, o.use_pubchem), (5, False, False, True))

    def test_columns_default_is_automatic(self):
        self.assertIsNone(agent.options_from_plan({"compounds": []}).columns)


if __name__ == "__main__":
    unittest.main()
