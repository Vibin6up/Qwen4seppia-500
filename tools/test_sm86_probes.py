"""Check generation and scoring without a network connection."""
import json
import unittest

import lane_bench as b
from sm86_wave import truncate
from sm86_evidence import example,grade
from sm86_probes import diagnose


class Probes(unittest.TestCase):
    def test_128k_unchanged(self):
        for i in range(8):
            for k in b.LONG:
                m=b.fixture('eight',k,i)[0]
                self.assertEqual(truncate(m,8769),m)
                for n in [245,2215]:
                    t=truncate(m,n)
                    self.assertEqual(t[1:],m[1:])
                    self.assertEqual(t[0]['content'].count('SIGNED RECORD '),3)
                    self.assertEqual(t[0]['content'].count('Log '),n)

    def test_evidence(self):
        refs=set()
        for i in range(8):
            _,answer=example(162,i,0)
            self.assertFalse(refs.intersection(answer['evidence']))
            refs.update(answer['evidence'])
            for budget in [0,131072,262144]:
                prompt,expected=example(162,i,budget)
                self.assertEqual(expected,answer)
                self.assertTrue(all(ref in prompt for ref in answer['evidence']))
                self.assertTrue(grade(json.dumps(answer),answer,'stop')['ok'])
                self.assertFalse(grade(json.dumps(answer),answer,'length')['ok'])

    def test_incorrect(self):
        _,a=example(162,1,0)
        text=json.dumps(a)
        self.assertFalse(grade(text,a,'stop',[a['path']])['ok'])
        for bad in ('{}', 'null',text.replace('false','0'),text.replace('null','"none"'),
                    text.replace('"rollback": null','"rollback": null, "rollback": null')):
            self.assertFalse(grade(bad,a,'stop')['ok'])
        bad=dict(a,new='LIMIT = 0')
        result=grade(json.dumps(bad),a,'stop')
        self.assertTrue(result['attribution'])
        self.assertFalse(result['revision'])

    def test_syntax_diagnosis_preserves_grade(self):
        key=b.task('code',402)[2]
        answer=f'def {key}(items):\n    """Linear time and space."""\n    return list(dict.fromkeys(items))'
        self.assertTrue(b.judge('code',402,answer))
        extra=answer+'\nHere is some more prose.'
        self.assertFalse(b.judge('code',402,extra))
        self.assertTrue(diagnose(402,extra)['prefix_pass'])
