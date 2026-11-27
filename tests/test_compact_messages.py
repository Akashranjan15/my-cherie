import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cherie_core import utils


def _assistant_with_tools(*call_ids):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
            for cid in call_ids
        ],
    }


def _tool_resp(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": f"result for {call_id}"}


def _assert_protocol_valid(test_case, compacted):
    """Verify compacted messages never start tail with a tool and never split assistant/tool pairs."""
    test_case.assertGreaterEqual(len(compacted), 1)
    test_case.assertEqual(compacted[0]["role"], "system")
    for idx, msg in enumerate(compacted):
        if idx > 0 and msg.get("role") == "tool":
            # Must belong to an earlier assistant with tool_calls in the same contiguous tool block
            prev_assistant = None
            for back in range(idx - 1, 0, -1):
                role = compacted[back].get("role")
                if role == "tool":
                    continue
                if role == "assistant" and compacted[back].get("tool_calls"):
                    prev_assistant = compacted[back]
                break
            test_case.assertIsNotNone(prev_assistant, f"Orphan tool message at index {idx}: {msg}")
            valid_ids = {tc.get("id") for tc in prev_assistant.get("tool_calls", [])}
            test_case.assertIn(msg.get("tool_call_id"), valid_ids)

        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected = [tc.get("id") for tc in msg["tool_calls"]]
            found = []
            j = idx + 1
            while j < len(compacted) and compacted[j].get("role") == "tool":
                found.append(compacted[j].get("tool_call_id"))
                j += 1
            test_case.assertEqual(found, expected, f"Assistant tool_calls at {idx} split from responses: {found} != {expected}")


class CompactMessagesTests(unittest.TestCase):
    def test_never_splits_assistant_tool_calls_when_keep_boundary_lands_mid_tools(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            _assistant_with_tools("c1", "c2", "c3"),
            _tool_resp("c1"),
            _tool_resp("c2"),
            _tool_resp("c3"),
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
        ]

        # Test every small `keep` value where naive slicing would land inside c1..c3
        for keep in range(1, len(messages)):
            compacted = utils.compact_messages(messages, keep=keep)
            _assert_protocol_valid(self, compacted)
            # Last message is always preserved
            self.assertEqual(compacted[-1]["content"], "a3")

    def test_preserves_active_trailing_tool_turn_even_when_larger_than_keep(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old user"},
            {"role": "assistant", "content": "old reply"},
            _assistant_with_tools("c1", "c2", "c3", "c4"),
            _tool_resp("c1"),
            _tool_resp("c2"),
            _tool_resp("c3"),
            _tool_resp("c4"),
        ]

        compacted = utils.compact_messages(messages, keep=2)
        _assert_protocol_valid(self, compacted)
        self.assertEqual(compacted[1]["content"], "[earlier context compacted]")
        self.assertEqual([m.get("tool_call_id") for m in compacted if m.get("role") == "tool"], ["c1", "c2", "c3", "c4"])

    def test_multiple_tool_turns_keep_complete_pairs_only(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "start"},
            _assistant_with_tools("a1"),
            _tool_resp("a1"),
            _assistant_with_tools("b1", "b2"),
            _tool_resp("b1"),
            _tool_resp("b2"),
            _assistant_with_tools("d1"),
            _tool_resp("d1"),
            {"role": "user", "content": "follow up"},
        ]

        compacted = utils.compact_messages(messages, keep=5)
        _assert_protocol_valid(self, compacted)
        kept_tool_ids = [m.get("tool_call_id") for m in compacted if m.get("role") == "tool"]
        # Turn b1+b2 and turn d1 must be intact; a1 was compacted away together with its assistant
        self.assertEqual(kept_tool_ids, ["b1", "b2", "d1"])


if __name__ == "__main__":
    unittest.main()
