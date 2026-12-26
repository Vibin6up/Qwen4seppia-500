"""Verify the 13 distinct synthetic inputs behind the 29 HKV83 requests."""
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


if __name__ == "__main__":
    unittest.main()
