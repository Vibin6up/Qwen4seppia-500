"""Verify synthetic long-history inputs and expected answers without inference."""
import hashlib
import json
import unittest

from four_clients import example


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FourClients(unittest.TestCase):
    def test_recorded_messages_and_answers(self):
        # Aggregate of unique (prompt hash, response hash) pairs from the recorded run.
        pairs = set()
        for i in range(4):
            for task in ("read", "correct", "edit") + (("ramp",) if i == 0 else ()):
                messages, answer = example(i, task)
                pairs.add(digest(json.dumps(messages)) + digest(answer))
        self.assertEqual(len(pairs), 13)
        self.assertEqual(digest("".join(sorted(pairs))),
                         "d28622d656810bb3a9ff233b7241d5b0b6060f5d2385a4ec9725485114d549b8")

    def test_invalid_inputs(self):
        for args in ((4, "read"), (-1, "read"), (1, "ramp"), (0, "unknown")):
            with self.assertRaises(ValueError):
                example(*args)
        for args in ((0, "ramp", "eight"), (6, "edit", "mixed"), (0, "read", "unknown")):
            with self.assertRaises(ValueError):
                example(*args)

    def check_layout(self, layout, count, expected):
        pairs = set()
        for agent in range(count):
            for task in ("read", "correct", "edit"):
                messages, answer = example(agent, task, layout)
                pairs.add(digest(json.dumps(messages)) + digest(answer))
        self.assertEqual(len(pairs), 3 * count)
        self.assertEqual(digest("".join(sorted(pairs))), expected)

    def test_eight(self):
        self.check_layout("eight", 8,
                          "2d3d933ba6aef90b773be217e9643c5c53c909f17e9ce178716ac6867ed6418c")

    def test_mixed(self):
        self.check_layout("mixed", 6,
                          "49c2500125e4d27544c805dff70bbfc089f531c3be472c23c3a8b6e04009472c")


if __name__ == "__main__":
    unittest.main()
