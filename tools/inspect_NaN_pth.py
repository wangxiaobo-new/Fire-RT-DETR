import torch
import os
pth = os.path.join(os.path.dirname(__file__), '..', 'NaN.pth')
print('Loading', pth)
state = torch.load(pth, map_location='cpu')
# state may contain keys like 'model' or 'outputs'
for k, v in state.items():
    print('KEY:', k, 'TYPE:', type(v))
    if isinstance(v, dict):
        for kk, vv in v.items():
            print('  SUBKEY:', kk, type(vv))
            try:
                if isinstance(vv, torch.Tensor):
                    t = vv
                elif isinstance(vv, dict) and 'outputs' in v:
                    t = vv['outputs']
                else:
                    t = vv
                if isinstance(t, torch.Tensor):
                    print('    shape', tuple(t.shape), 'finite_all', torch.isfinite(t).all().item(), 'any_nan', torch.isnan(t).any().item(), 'any_inf', torch.isinf(t).any().item())
                    print('    sample:', t.flatten()[:10])
            except Exception as e:
                print('    could not inspect:', e)
    else:
        try:
            if isinstance(v, torch.Tensor):
                t = v
                print('  shape', tuple(t.shape), 'finite_all', torch.isfinite(t).all().item(), 'any_nan', torch.isnan(t).any().item(), 'any_inf', torch.isinf(t).any().item())
        except Exception:
            pass
print('Done')
