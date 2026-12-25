import unittest
from ai2_recall import compare, measure, rerank, evaluate


def box(x, s, image=1, cat=0):
    return dict(image_id=image, category_id=cat, bbox=[x, 0, 10, 10], score=s)


class Check(unittest.TestCase):
    def test_negative(self):
        self.assertEqual(measure({1: [], 2: []}, [box(0, .73, 2)])[0]['negative_fp'], 1)

    def test_budget_and_duplicates(self):
        gt = {1: [box(0, 1), box(20, 1)], 2: []}
        r = compare(gt, [box(0, .9), box(0, .8), box(0, .7, 2), box(20, .65), box(20, .5)])
        self.assertEqual(r['delta_tp'], 1)
        self.assertEqual(r['revised_budget']['negative_fp'], 0)

    def test_tie(self):
        self.assertEqual(measure({1: [box(0, 1)]}, [box(0, .8), box(30, .8)], 0)[1]['tp'], 0)

    def test_isolation(self):
        ps = [box(0, .8), box(0, .7, 2), box(0, .5, cat=1)]
        self.assertEqual(list(rerank(ps)), ps)

    def test_wrong_split(self):
        with self.assertRaises(ValueError):
            evaluate('v2_dcca_r03_seed1', b'{}', b'[]')

    def test_failure_case(self):
        gt = {1: [box(0, 1)], 2: []}
        r = compare(gt, [box(0, .75), box(0, .7, 2), box(0, .6, 2)])
        self.assertEqual(r['delta_tp'], -1)


if __name__ == '__main__':
    unittest.main()
