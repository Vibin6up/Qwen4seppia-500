import unittest
import cooperate as c


class Coop(unittest.TestCase):
    def test_known(self):
        for seed in (3912, 3913):
            for kind in ('tree', 'clue'):
                keys = dict(c.puzzle(kind, seed, i) for i in range(32))
                def call(messages):
                    return keys[messages[0]['content']], dict(finish="stop")
                for n in (2, 4, 8):
                    for q in {16, n*4}:
                        for p in ('stripe', 'solo', 'board'):
                            stats = c.episode(n, kind, seed, q, p, call)
                            self.assertEqual(q, len(stats['rows']))
                            self.assertEqual(stats['fragments'] + stats['duplicates'], q)
                            if p == 'stripe':
                                self.assertEqual(stats['unique'], q if kind=='tree' else q//2)

    def test_stop(self):
        def truncated(messages):
            return 'invalid', dict(finish='length')
        self.assertEqual(c.episode(2, 'clue', 3912, 8, 'stripe', truncated)['unique'], 0)
        self.assertEqual(c.solutions('clue', {0, 2, 4, 5}), 1)

    def test_foreign(self):
        def wrong(messages):
            return c.puzzle('tree', 3912, 0)[1], dict(finish='stop')
        with self.assertRaisesRegex(RuntimeError, 'foreign'):
            c.episode(2, 'tree', 3912, 8, 'stripe', wrong)
