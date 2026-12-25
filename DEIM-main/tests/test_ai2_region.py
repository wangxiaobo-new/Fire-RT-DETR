"""CPU operator checks; optional --integration uses the real project stack."""
import sys
from pathlib import Path
import torch
from torch import nn

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/'engine/deim'), str(root.parent/'tools')]
from ai2_region import RegionHead, apply_c3, region_loss, regions
from ai2_region_plan import MODES, make
from ai2_region_probe import audit


def core(x, region_gain=None):
    g = 1. if region_gain is None else region_gain
    return x + g * x.square() + g * x.sin()


def check():
    for seed in range(3):
        for group in MODES:
            name, cfg = make(group, seed)
            assert name.endswith('seed'+str(seed))
            assert ('loss_region' in cfg['DEIMCriterion']['weight_dict']) == (group in ('b','d','e','m','dp'))
    x = torch.randn(2, 256, 5, 8, requires_grad=True)
    head = RegionHead(256)
    assert sum(p.numel() for p in head.parameters()) == 257
    for mode in set(MODES.values()):
        y, _ = apply_c3(core, x, head, mode)
        assert torch.equal(y, core(x))
    assert torch.equal(apply_c3(core, x, None, 'off', 0.)[0], x)
    with torch.no_grad():
        head.bias.fill_(1.)
    z, g = head(x)
    assert torch.allclose(apply_c3(core,x,head,'full')[0]-apply_c3(core,x,head,'residual')[0], (g-1)*x, atol=3e-6)
    t = [{'boxes': torch.tensor([[.2,.3,.01,.01],[.2,.3,.01,.01],[.9,.9,0.,0.]])}, {'boxes':torch.empty(0,4)}]
    pos, neg = regions(z,t)
    assert pos.sum() == 1 and neg.sum() == 31
    t[1]['region_verified_empty'] = True
    t[1]['region_valid'] = torch.ones(5,8,dtype=torch.bool)
    t[1]['region_valid'][0] = False
    assert regions(z,t)[1].sum() == 63
    region_loss(z,t).backward()
    assert head.weight.grad.isfinite().all() and head.weight.grad.abs().sum() > 0
    assert region_loss(z[:1], [{'boxes':torch.empty(0,4)}]).item() == 0
    gt = dict(images=[{'id':1},{'id':2}], categories=[{'id':1}], annotations=[dict(id=9,image_id=1,category_id=1,bbox=[0,0,3,3])])
    preds = [dict(image_id=i,category_id=1,bbox=[0,0,3,3],score=s) for i,s in [(1,.8),(1,.7),(2,.75)]]
    r = audit(gt,preds,[2]); assert r['fixed']['fppi']==1 and r['r90']['fppi']==0 and r['r90']['small_recall']==1
    assert audit(gt,[])['r90'] is None
    print('PASS: 24 plans, gate algebra, labels, gradient and validation metrics')


def integration():
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(root/'configs/paper_v2/v2_dcca_r03_seed0.yml'))
    base = cfg.model.eval()
    x = torch.randn(2,3,512,512)
    with torch.no_grad():
        ref = base(x)
    for group in ['b','c','d','e','m']:
        name, _ = make(group,0)
        cfg = YAMLConfig(str(root/'configs/paper_v2'/(name+'.yml')))
        model = cfg.model.eval()
        missing, extra = model.load_state_dict(base.state_dict(), strict=False)
        assert set(missing)=={'encoder.region_head.weight','encoder.region_head.bias'} and not extra
        with torch.no_grad():
            out = model(x)
            assert out.keys()==ref.keys()
            for k in ('pred_boxes','pred_logits'):
                torch.testing.assert_close(out[k],ref[k])
        targets = [dict(boxes=torch.tensor([[.5,.5,.1,.1]]),labels=torch.tensor([0])) for _ in range(2)]
        out = model.train()(x, targets)
        losses = cfg.criterion(out,targets)
        assert sum('region' in key for key in losses)==int(group!='c')
        sum(losses.values()).backward()
        grad = model.encoder.region_head.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum()>0
        print('PASS integration', group)
        del model, out, losses, cfg


if __name__ == '__main__':
    check()
    if '--integration' in sys.argv:
        integration()
