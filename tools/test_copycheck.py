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

    def test_chain(self):
        self.assertEqual(json.dumps(copycheck.chain(120, 1)), json.dumps(copycheck.chain(120, 1)))
        for size in copycheck.CHAINS:
            (ask1, want1), (ask2, want2), (ask3, want3) = copycheck.chain(size, 2)
            original = ask1.split("\n\n")[0].splitlines()[1:]
            self.assertEqual((len(original), len(want1), len(want2), len(want3)), (size, size, size, 40))
            first = [i for i in range(size) if original[i] != want1[i]]
            second = [i for i in range(size) if want1[i] != want2[i]]
            self.assertEqual((len(first), len(second)), (5, 5))
            for i in first:      # every change is named in the request and really changes the line
                self.assertIn(f"- setting_{i:04} becomes {want1[i].split(' = ')[1]}", ask1)
            for i in second:
                self.assertIn(f"- setting_{i:04} becomes {want2[i].split(' = ')[1]}", ask2)
            self.assertNotIn("Settings file.", ask2)
            start = int(want3[0][8:12])
            self.assertEqual(want3, want2[start:start + 40])
            # The third turn covers lines changed in both earlier turns, so a stale copy is detectable.
            self.assertEqual(sum(start <= i < start + 40 for i in first), 2)
            self.assertEqual(sum(start <= i < start + 40 for i in second), 2)
            stale = copycheck.grade("\n".join(original[start:start + 40]), want3)
            self.assertFalse(stale["ok"])
            self.assertGreaterEqual(stale["wrong"], 2)

    def test_continued(self):
        tasks = copycheck.continued()
        self.assertEqual(len({json.dumps(body) for _, body, _ in tasks}), 4)
        for name, body, want in tasks:
            self.assertEqual((body["temperature"], body["top_k"], len(want)), (1.0, 20, 40))
            self.assertIn("write a story", body["messages"][0]["content"])
            self.assertTrue(all(line.startswith("Item ") for line in want))
            self.assertGreater(body["max_tokens"], 40 * 34 + 600)
        # Plain copy cases are unchanged by adding the sampled ones.
        self.assertEqual(copycheck.cases()[0][1]["temperature"], 0)

    def test_divergence(self):
        self.assertIsNone(copycheck.divergence("abc", "abc"))
        self.assertEqual(copycheck.divergence("abcd", "abXd"), 2)
        self.assertEqual(copycheck.divergence("abc", "abcd"), 3)


if __name__ == "__main__":
    unittest.main()
