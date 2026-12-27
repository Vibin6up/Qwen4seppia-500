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

    def check_layout(self, layout, count, expected, *, direct_edit=False):
        pairs = set()
        for agent in range(count):
            for task in ("read", "correct", "edit"):
                messages, answer = example(agent, task, layout, direct_edit=direct_edit)
                pairs.add(digest(json.dumps(messages)) + digest(answer))
        self.assertEqual(len(pairs), 3 * count)
        self.assertEqual(digest("".join(sorted(pairs))), expected)

    def test_solo(self):
        for layout, fingerprint in (
            ("solo256", "92f449dde31e841697b134f5afb76244c6befde63b93907004868e0f97a34c6d"),
            ("solo512", "c080e424f2c3ed38b252eeee87417fcef856673e56c1849a29c20ab2334994e6"),
            ("solo1m", "7a61d758baa7742506a9de26f0619ad1f0e6a747206bbd612453c9c65d951cd3"),
        ):
            with self.subTest(layout=layout):
                self.check_layout(layout, 1, fingerprint)
                with self.assertRaises(ValueError):
                    example(1, "read", layout)
                with self.assertRaises(ValueError):
                    example(0, "ramp", layout)
        for task in ("read", "correct", "edit"):
            self.assertEqual(example(0, task, "solo256"), example(0, task, "four"))

    def test_single_agent_extrapolation(self):
        self.check_layout("solo2m", 1,
                          "c57d73ae5b3027179afdd833be55793ada8069bad4702778ced2d1fc15fce3d0",
                          direct_edit=True)
        self.check_layout("solo3m", 1,
                          "a32916c4a4939bb380b6ec549c4903e8125daf6baa3731539b9095375d63cfc3",
                          direct_edit=True)

    def test_direct_edit_preserves_payload(self):
        for layout, count, fingerprint in (
            ("solo1m", 1, "54531bed71ab8e116077b65c1ed742bd8580610f0a6638f8a043506c024a6553"),
            ("pair1m", 2, "7a66b1bcd1a35e7b8f5ca69c3575dbf4d1245666774bf7b0e8fba65214cdd106"),
            ("quad512", 4, "5569be8ae2303f7e1773217989cb8ab9a96172654c4ee362c788b5ed593e13fe"),
        ):
            with self.subTest(layout=layout):
                self.check_layout(layout, count, fingerprint, direct_edit=True)
                with self.assertRaises(ValueError):
                    example(count, "read", layout)
                for i in range(count):
                    prior, expected = example(i, "edit", layout)
                    direct, answer = example(i, "edit", layout, direct_edit=True)
                    self.assertEqual(expected, answer)
                    self.assertEqual(prior[:-1], direct[:-1])
                    self.assertNotIn("Line 1:", direct[-1]["content"])
                    self.assertIn("Start directly with CODES.", direct[-1]["content"])

    def test_eight(self):
        self.check_layout("eight", 8,
                          "2d3d933ba6aef90b773be217e9643c5c53c909f17e9ce178716ac6867ed6418c")

    def test_mixed(self):
        self.check_layout("mixed", 6,
                          "49c2500125e4d27544c805dff70bbfc089f531c3be472c23c3a8b6e04009472c")


if __name__ == "__main__":
    unittest.main()
