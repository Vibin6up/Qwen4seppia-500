"""CPU-only tests for copycheck. No server, GPU or model."""
import json
import unittest

import copycheck


class Copy(unittest.TestCase):
    def test_cases_are_fixed(self):
        a, b = copycheck.cases(), copycheck.cases()
        self.assertEqual(json.dumps([x[1:] for x in a]), json.dumps([x[1:] for x in b]))
        self.assertEqual([x[0] for x in a], ["150-1", "150-2", "400-1", "400-2", "1000-1", "1000-2"])
        for name, body, want in a:
            text = body["messages"][0]["content"]
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(all(line in text for line in want[:-1]), name)
            self.assertTrue(want[-1].startswith("TOTAL="))
            self.assertEqual(int(want[-1][6:]), sum(int(w.split("count ")[1][:3]) for w in want[:3]))
            self.assertGreaterEqual(body["max_tokens"], len(want) * 30)

    def test_grade(self):
        _, _, want = copycheck.cases()[0]
        good = "\n".join(want)
        self.assertEqual(copycheck.grade(good + "\n", want), dict(lines=41, wrong=0, first_wrong=None,
                                                                   extra=0, total_ok=True, ok=True))
        swapped = want[:5] + [want[5].replace("count", "counts")] + want[6:]
        g = copycheck.grade("\n".join(swapped), want)
        self.assertEqual((g["wrong"], g["first_wrong"], g["ok"], g["total_ok"]), (1, 5, False, True))
        short = copycheck.grade("\n".join(want[:10]), want)
        self.assertEqual((short["wrong"], short["first_wrong"], short["total_ok"], short["ok"]), (31, 10, False, False))
        chatty = copycheck.grade("Here you go:\n" + good, want)
        self.assertFalse(chatty["ok"])
        self.assertEqual(chatty["extra"], 1)
        self.assertFalse(copycheck.grade("", want)["ok"])

    def test_divergence(self):
        self.assertIsNone(copycheck.divergence("abc", "abc"))
        self.assertEqual(copycheck.divergence("abcd", "abXd"), 2)
        self.assertEqual(copycheck.divergence("abc", "abcd"), 3)


if __name__ == "__main__":
    unittest.main()
