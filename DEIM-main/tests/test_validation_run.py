"""Run with python tests/test_validation_run.py; requires PyYAML only."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validation_run as vr


def row(epoch, ap, ap50):
    return json.dumps(dict(epoch=epoch, test_coco_eval_bbox=[ap, ap50, .35] + [0]*5 + [.68, 0, 0, 0]))


class Audit(unittest.TestCase):
    def test_plans(self):
        configs = list((vr.ROOT / 'configs/paper_v2').glob('*.yml'))
        self.assertGreaterEqual(len(configs), 25)
        for p in configs:
            cfg, args = vr.plan(p.stem)
            self.assertEqual(args[4], p.stem.split('_seed')[-1])
            self.assertEqual('--use-amp' in args, cfg['use_amp'])

    def test_same_epoch_and_tie(self):
        rows = [row(0, .4, .98), row(1, .5, .8), row(2, .5, .9)]
        self.assertEqual(vr.summarize(rows, 3), dict(epoch=1, AP=.5, AP50=.8, AP75=.35, AR100=.68))

    def test_invalid_logs(self):
        first = row(0, .4, .9)
        for logs in ([first], [first, first], [first, row(2, .5, .9)],
                     [first, row(1, float('nan'), .8)], [first, row(1, 54, .8)]):
            with self.assertRaises(ValueError):
                vr.summarize(logs, 2)

    def test_path(self):
        with self.assertRaises(ValueError):
            vr.plan('../v2_full_seed0')


if __name__ == '__main__':
    unittest.main()
