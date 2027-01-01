"""CommonMark inline backtick run-length matching and .NET generic arity backticks must not swallow `<tool_call>` tags."""
from __future__ import annotations

import random
import unittest

from serve.frontend import OutputParser, ends_in_a_quote
from serve.models.qwen4 import MARK, Qwen4
from serve.output_parser import CodeTracker

CALL = "<tool_call>\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n</function>\n</tool_call>"
QWEN4_CALL = (
    f"{MARK['<tool_call>']}\n<function=write>\n<parameter=path>\nfile.txt\n</parameter>\n"
    f"</function>\n{MARK['</tool_call>']}"
)
SCHEMA = [{"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
HEAD = "ok</think>\n\n"
QWEN4_HEAD = f"ok{MARK['</think>']}\n\n"
WIDTHS = (1, 3, 7, 0, 100_000)


def _feed_chunks(parser, text: str, width: int):
    evs, rnd, i = [], random.Random(7), 0
    while i < len(text):
        k = width or rnd.randint(1, 9)
        evs += parser.feed(text[i:i + k])
        i += k
    return evs + parser.finish()


def _calls(evs):
    return [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]


def _content(evs):
    return "".join(e.text or "" for e in evs if e.kind == "content")


class InlineBacktickAndArity(unittest.TestCase):
    def assert_parsed(self, body: str, want_calls: list[tuple[str, dict]]):
        """Verify OutputParser and Qwen4 parser agree across chunk widths."""
        for width in WIDTHS:
            for stream_tools in (True, False):
                p = OutputParser(thinking=True, tools=SCHEMA, stream_tools=stream_tools)
                evs = _feed_chunks(p, HEAD + body, width)
                self.assertEqual(_calls(evs), want_calls, (width, stream_tools, body))
                if not want_calls:
                    self.assertEqual(_content(evs), body)

            q4_body = body.replace(CALL, QWEN4_CALL) if want_calls else body
            p4 = Qwen4().parser(thinking=True, tools=SCHEMA)
            evs4 = _feed_chunks(p4, QWEN4_HEAD + q4_body, width)
            self.assertEqual(_calls(evs4), want_calls, ("qwen4", width, body))

    def test_dotnet_generic_arity_inside_inline_code_keeps_tool_call(self):
        """`Action`3<Player,ItemData,Piece>` contains an inner arity backtick and closes at the trailing backtick."""
        want = [("write", {"path": "file.txt"})]
        self.assert_parsed("Inspect `Action`3<Player,ItemData,Piece>` then update.\n" + CALL, want)
        self.assert_parsed("Inspect `Action`3<Player,ItemData,Piece>` " + CALL, want)
        self.assert_parsed("Types `Func`2<int,string>` and `Action`3<A,B,C>`.\n" + CALL, want)

    def test_bare_dotnet_generic_arity_outside_inline_code_keeps_tool_call(self):
        """Bare System.Action`3<T1,T2,T3> outside inline code must not open a code span."""
        want = [("write", {"path": "file.txt"})]
        self.assert_parsed("Calling System.Action`3<T1,T2,T3> now.\n" + CALL, want)
        self.assert_parsed("Calling System.Action`3<T1,T2,T3> " + CALL, want)
        self.assert_parsed("Use _Helper2`1<T> before editing.\n" + CALL, want)

    def test_mismatched_commonmark_run_lengths_keep_tool_call(self):
        """CommonMark matches closing backtick runs strictly by length: ``a ` b`` closes cleanly."""
        want = [("write", {"path": "file.txt"})]
        self.assert_parsed("Literal ``a ` b`` then call.\n" + CALL, want)
        self.assert_parsed("Literal ``a ` b`` " + CALL, want)
        self.assert_parsed("Triple ```x `` y ` z``` done.\n" + CALL, want)

    def test_unclosed_double_backtick_with_inner_single_backtick_still_quotes_call(self):
        """A single backtick inside an open `` span must not close the `` span prematurely."""
        self.assert_parsed("Example ``\ninner ` tick\n" + CALL + "\n``\n", [])
        self.assert_parsed("Example ``inner ` tick " + CALL + "``", [])

    def test_multiline_inline_code_spans(self):
        """Multiline spans opened at EOL stay open until matched by an equal-length run."""
        want = [("write", {"path": "file.txt"})]
        # Closed on a later line with matching length -> call fires
        self.assert_parsed("See ``\nline with ` single\nclose here``\n" + CALL, want)
        # Still open across lines -> call is quoted
        self.assert_parsed("See ``\nline with ` single\n" + CALL + "\n", [])
        # Single-backtick span opened at EOL with .NET arity inside, closed on later line -> call fires
        self.assert_parsed("See `\nAction`3<A,B,C>`\n" + CALL, want)
        # Blank line ends paragraph and resets open span -> call fires
        self.assert_parsed("See ``\nunclosed span\n\n" + CALL, want)

    def test_fenced_code_block_interactions(self):
        """Fenced code blocks quote calls and do not leak inline backtick state across fences."""
        want = [("write", {"path": "file.txt"})]
        # Call inside fenced block with .NET arity text stays quoted
        self.assert_parsed("```csharp\n// System.Action`3<T1,T2,T3>\n" + CALL + "\n```\n\nDone.", [])
        # Inline arity before a fence, then a call after the fence closes
        self.assert_parsed("Type `Action`3<A,B,C>`:\n```\ncode\n```\n\n" + CALL, want)
        # Double-backtick inline span before a fence, then a call after the fence closes
        self.assert_parsed("Use ``a ` b``:\n```python\nx = 1\n```\n" + CALL, want)

    def test_is_arity_backtick_rules(self):
        self.assertTrue(CodeTracker._is_arity_backtick("Action`3", 6))
        self.assertTrue(CodeTracker._is_arity_backtick("System.Action`3<T>", 13))
        self.assertTrue(CodeTracker._is_arity_backtick("Tuple2`1", 6))
        self.assertTrue(CodeTracker._is_arity_backtick("_Foo`9", 4))
        self.assertFalse(CodeTracker._is_arity_backtick("123`4", 3))
        self.assertFalse(CodeTracker._is_arity_backtick(" `3", 1))
        self.assertFalse(CodeTracker._is_arity_backtick("`3", 0))
        self.assertFalse(CodeTracker._is_arity_backtick("Action`", 6))
        self.assertFalse(CodeTracker._is_arity_backtick("Action`a", 6))
        self.assertFalse(CodeTracker._is_arity_backtick("Action`\u00b2", 6))

    def test_ends_in_a_quote_with_trailing_backtick(self):
        cases = (
            ("it extracts `", True),
            ("System.Action`3<T> and `", True),
            ("Use `Action`3<A,B,C>`", False),
            ("Use `Action`3<A,B,C>` and `", True),
            ("Use ``a ` b``", False),
            ("Use ``a ` b`` and `", True),
            ("Use ``a `", False),
            ("look at `\nclosed`", False),
            ("look at ``\nstill open `", False),
        )
        for text, want in cases:
            for width in (1, 3, 0):
                with self.subTest(text=text, width=width):
                    p = OutputParser(thinking=False)
                    step = width or len(text) or 1
                    for i in range(0, len(text), step):
                        p.feed(text[i:i + step])
                    self.assertEqual(ends_in_a_quote(p), want)


if __name__ == "__main__":
    unittest.main()
