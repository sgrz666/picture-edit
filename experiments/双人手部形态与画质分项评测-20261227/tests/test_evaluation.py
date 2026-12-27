"""Run with python -B -m unittest discover -s tests in this experiment directory."""
import sys
from pathlib import Path
import unittest
import json

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'scripts'))
from evaluate import locate, measure, calibrate, handlist, RULE
from inputs import expanded, sha
from metrics import curve, interval


def hand(label,score):
    return dict(label=label,scores={'spaceA':score})


class Assignment(unittest.TestCase):
    def test_neighbour_and_duplicate(self):
        hands=[dict(slot='a',box=[0,0,100,100]),dict(slot='b',box=[15,15,45,45])]
        r=dict(slot='a',det=[dict(p=.2,xy=[15,15,45,45],c=1),dict(p=.9,xy=[16,15,44,45],c=0)])
        self.assertEqual(set(locate(r,hands)),{'b'})
        self.assertEqual([d['state'] for d in r['det']],['duplicate','other'])

    def test_equal_and_outside(self):
        hands=[dict(slot=i,box=[0,0,100,100]) for i in range(2)]
        r=dict(slot=None,det=[dict(p=.3,xy=[5,5,95,95]),dict(p=.2,xy=[85,85,121,121])])
        self.assertFalse(locate(r,hands))
        self.assertEqual([d['state'] for d in r['det']],['ambiguous','outside'])

    def test_clipping(self):
        self.assertEqual(expanded([0,1,13,14],[17,16]),[0,0,17,16])

    def test_missing_and_unknown(self):
        items=[hand('narrow_adhesion',None),hand('fused_fingers',[1,.25,.9]),
               hand('normal_closed_fingers',None),hand('natural_separated',[0,.85,.2]),
               hand('unassessable_occluded',[1,.91,.3])]
        q=measure(items,'spaceA',.25)
        self.assertEqual((q['tp'],q['fn'],q['fp'],q['tn'],q['pos_missing'],q['neg_missing'],q['unknown_alert']),(0,2,0,1,2,1,1))
        self.assertEqual(q['covered'],.4)
        self.assertEqual(measure(items,'spaceA',.24)['tp'],1)

    def test_tied_scores(self):
        p=[hand('fused_fingers',None),hand('natural_separated',None)]
        self.assertAlmostEqual(curve(p,'spaceA')['roc_auc'],.5)
        self.assertAlmostEqual(curve(p,'spaceA')['average_precision'],.5)
        self.assertTrue(interval(0,22)[1]>.14)

    def test_reference(self):
        metrics=json.loads((BASE/'output/evaluation_summary.json').read_bytes())
        for split,p,n,u in [('pilot',8,42,14),('rest',14,130,112),('all',22,172,126),('strict',9,111,104)]:
            for arm,m in metrics['split'][split].items():
                for setting in ('default','pilot'):
                    row=m[setting]
                    self.assertEqual((row['p'],row['n'],row['u']),(p,n,u))
                    self.assertEqual(row['tp']+row['fn'],p)
                    self.assertEqual(row['fp']+row['tn']+row['neg_missing'],n)
        self.assertEqual(metrics['historical']['C1_fusion']['vs_v3']['tp'],8)
        self.assertEqual(metrics['count']['all']['gate'],65)
        self.assertEqual(metrics['quality']['vs_c1_texture']['n'],148)
        self.assertEqual(json.loads((BASE/'output/checks.json').read_bytes())['inference_rows'],2720)


if __name__=='__main__':
    unittest.main()
