import unittest
from cellgemma_screen import ranked_sentence, parse_residual
from viability import summarize

class TestCore(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(ranked_sentence(["A","B","C"],[0,1,2]),"C B")
    def test_residual(self):
        self.assertEqual(parse_residual("+A -B +A +X",["A","B"]),(["A"],["B"]))
    def test_matched(self):
        base=dict(compound_id="synthetic",context="synthetic",condition_id="a",source="unit-test")
        a=dict(base,cell_line="T",cell_type="malignant",relative_viability="0.25")
        b=dict(base,cell_line="N",cell_type="nonmalignant",relative_viability="0.75")
        self.assertEqual(summarize([a,b])[0]["selectivity_difference"],0.5)
        self.assertIsNone(summarize([a])[0]["selectivity_difference"])
        with self.assertRaises(ValueError):
            summarize([a,a])
