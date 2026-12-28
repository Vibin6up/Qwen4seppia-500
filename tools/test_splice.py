import contextlib
import io
import json
import re
import unittest
from dataclasses import replace
from time import perf_counter

from splice_sessions import jobs, primes, Pressure, trial
from splice_schedule import modify


def fake(msgs, cache, limit):
    doc=msgs[0]['content']
    row=dict(first=perf_counter(),prompt=31890 if ' shared.' in doc else 8150,
             cached=31872 if len(msgs)>1 and cache else 0,finish="stop")
    if len(msgs)==1:
        return 'OK',row
    task = re.search(r'RECORD (\d)',msgs[2]['content'])[1]
    val = re.search(r'Signed RECORD '+task+r' = (\d+)',doc)[1]
    tail = re.search(r'\d{7}',msgs[-1]['content'])[0]
    return val+' '+tail,row


class Tests(unittest.TestCase):
    def test_scope_and_early_edit(self):
        a,b=jobs(6912,2,True)
        self.assertEqual(len(primes([a,b])),1)
        for other in [replace(b,scope='other'),replace(b,document='x'+b.document)]:
            self.assertEqual(primes([a,other]),[])
        self.assertEqual(primes([replace(a,scope=''),replace(b,scope='')]),[])
        self.assertEqual(primes(jobs(7712,8,False)),[])
        self.assertEqual(primes([a]),[])

    def test_pressure(self):
        p=Pressure(8)
        self.assertEqual([p.admit(i,False) for i in (7,8,7,5,4,5)],
                         [True,False,False,False,True,True])
        self.assertTrue(p.admit(8,True))

    def test_trials(self):
        for mode in ('auto','normal','pressure','always'):
            log=io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()):
                trial(mode,6912,lambda:None,log,fake)
            records=list(map(json.loads,log.getvalue().splitlines()))
            self.assertEqual(records[-1]['phase'],'correction')
            self.assertTrue(all(row.get('passed',True) for row in records))
            if mode in ('pressure','always'):
                self.assertEqual(bool(records[1]['rows'][0]['cached']),mode=='always')

    def test_no_followup_on_error(self):
        log=io.StringIO()
        with self.assertRaises(RuntimeError), contextlib.redirect_stdout(io.StringIO()):
            trial('normal',6912,lambda:None,log,lambda *args: ('error',fake(*args)[1]))
        self.assertEqual(len(log.getvalue().splitlines()),1)

    def test_source_drift(self):
        with self.assertRaises(ValueError):
            modify('different build')

class TimingTests(unittest.TestCase):
    def setUp(self):
        self.groups=[dict(task=k, seconds=2, rows=[
            dict(i=i,ok=True,foreign=False,finish='stop',start=0,first=.5,
                 last=1.75,end=2,nt=15) for i in range(8)])
            for k in ['cached','correct','edit','repeat']]

    def test_wall_time(self):
        from splice_metrics import timings
        result = timings(self.groups)
        self.assertEqual(result['aggregate'],60)
        self.assertEqual(result['first_s'],2)
        self.assertEqual(result['remaining_s'],6)
        self.assertEqual(result['p95_ms'],500)

    def test_incomplete_or_corrupt(self):
        from splice_metrics import timings
        with self.assertRaises(ValueError):
            timings(self.groups[:-1])
        self.groups[1]['rows'][0]['foreign']=True
        with self.assertRaises(ValueError):
            timings(self.groups)

class ReplayTests(unittest.TestCase):
    def test_validate_saved_session(self):
        import splice_sessions as s
        import splice_replay as replay
        from unittest.mock import patch
        def send(messages,cache=False,limit=32):
            text,row=fake(messages,cache,limit)
            if len(messages)==1 and limit==32:
                text='OK'
            return text,dict(row,t=row['first'],end=row['first'],sha=s.digest(text))
        for arm in ('auto8','park8'):
            stream=io.StringIO()
            original = s.trial
            def simulated(*args):
                return original(*args,send=send)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(s,'sleep'), \
                    patch.object(s,'call',send),patch.object(s,'open',return_value=contextlib.nullcontext(stream)), \
                    patch.object(s,'trial',simulated):
                s.run(arm,8,lambda:None)
            records=list(map(json.loads,stream.getvalue().splitlines()))
            result=replay.review(records,arm)
            self.assertEqual(sum(v['verified'] for v in result.values()),64 if arm=='auto8' else 80)
            with self.assertRaises(ValueError):
                replay.review(records[:-1],arm)
            records[0]['rows'][0]['sha']='wrong'
            with self.assertRaises(ValueError):
                replay.review(records,arm)
