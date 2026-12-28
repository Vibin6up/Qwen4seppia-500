import json
import unittest

from sm86_diagnose import classify,example


class Diagnose(unittest.TestCase):
    def test_strict(self):
        _,obj=example(162,1,0)
        text=json.dumps(obj)
        self.assertTrue(classify(text,obj,'stop',[])['strict']['ok'])
        wrapped='`'*3+'json\n'+text+'\n'+'`'*3
        a=classify(wrapped,obj,'stop',[])
        self.assertTrue(a['wrapped_ok'])
        self.assertFalse(a['strict']['ok'])
        self.assertFalse(classify(wrapped,obj,'length',[])['wrapped_ok'])
        self.assertFalse(classify(wrapped,obj,'stop',[obj['path']])['wrapped_ok'])
        self.assertFalse(classify(wrapped+' extra',obj,'stop',[])['wrapped_ok'])
