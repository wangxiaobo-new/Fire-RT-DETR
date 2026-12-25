import sys
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / 'engine/backbone')]
from ai2_depth import AI2Depth
from ai2_plan import MODES, build
from validation_run import plan
import yaml


def check():
    torch.manual_seed(12)
    for mode in MODES:
        for seed in range(3):
            path, text = build(mode, seed)
            cfg, args = plan(path.stem)
            assert cfg == yaml.safe_load(text) and '--use-amp' not in args and int(args[4]) == seed
    for mode in ['center', 'centermean', 'uniform', 'self']:
        for c, n in [(64, 6), (128, 3), (8, 2)]:
            m = AI2Depth(c, n, mode)
            x = torch.randn(2, c, 5, 7, requires_grad=True)
            h = [torch.randn_like(x, requires_grad=True) for _ in range(n-1)]
            y = m(n-1, x, h)
            assert torch.equal(x, y)
            y.square().mean().backward()
            assert m.out_proj.weight.grad.abs().sum() > 0 and m.query.grad.abs().sum() == 0
            with torch.no_grad():
                torch.nn.init.eye_(m.out_proj.weight[:, :, 0, 0])
            m.zero_grad()
            y = m(n-1, x, h)
            mean = torch.stack([x, *h]).mean(0)
            target = mean if mode.startswith('center') else x + (x if mode == 'self' else mean)
            torch.testing.assert_close(y, target)
            y.square().mean().backward()
            assert all(torch.isfinite(p.grad).all() for p in m.parameters())
            assert bool(m.query.grad.abs().sum() > 0) == (mode == 'center')
            if mode.startswith('center'):
                assert torch.equal(m(n-1, x, [x]*(n-1)), x)
    print('AI2: 18 plans and 12 CPU forward/backward cases passed')


if __name__ == '__main__':
    check()
