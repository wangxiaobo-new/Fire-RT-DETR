import torch
from mmengine import Config
import sys

cfg_path = 'VMamba/detection/configs/detr/detr.py'
print('Loading config from', cfg_path)
cfg = Config.fromfile(cfg_path)
ckpt_path = cfg.get('load_from')
if not ckpt_path:
    print('No load_from found in config; exiting')
    sys.exit(1)
print('Checkpoint path/url:', ckpt_path)
print('repr(load_from):', repr(ckpt_path))

# load checkpoint state_dict (torch hub handles both urls and local paths)
print('Loading checkpoint (this may take a while)...')
import os
print('os.path.exists(load_from) =', os.path.exists(ckpt_path))
if os.path.exists(ckpt_path):
    print('Using torch.load for local file')
    ckpt = torch.load(ckpt_path, map_location='cpu')
else:
    print('Treating as URL; using torch.hub loader')
    ckpt = torch.hub.load_state_dict_from_url(ckpt_path, progress=True, map_location='cpu')
if 'state_dict' in ckpt:
    ckpt_state = ckpt['state_dict']
else:
    ckpt_state = ckpt
print('Checkpoint keys:', len(ckpt_state))

# Read expected head shapes from config
num_classes = cfg.model.get('bbox_head', {}).get('num_classes', None)
loss_cls_cfg = cfg.model.get('bbox_head', {}).get('loss_cls', {})
use_sigmoid = loss_cls_cfg.get('use_sigmoid', False)
embed_dims = cfg.model.get('bbox_head', {}).get('embed_dims', 256)
if num_classes is None:
    print('Could not read bbox_head.num_classes from config; exiting')
    sys.exit(1)
cls_out_channels = num_classes if use_sigmoid else num_classes + 1

print('\nExpected classification out channels (cls_out_channels):', cls_out_channels)
print('Expected fc_cls weight shape: (cls_out_channels, embed_dims) =', (cls_out_channels, embed_dims))
print('Expected fc_reg weight shape: (4, embed_dims)')

def get_ckpt_tensor(k):
    if k in ckpt_state:
        return ckpt_state[k]
    if ('model.' + k) in ckpt_state:
        return ckpt_state['model.' + k]
    return None

keys_of_interest = [
    'bbox_head.fc_cls.weight',
    'bbox_head.fc_cls.bias',
    'bbox_head.fc_reg.weight',
    'bbox_head.fc_reg.bias',
    'backbone.conv1.weight',
    'backbone.layer1.0.conv1.weight',
    'transformer.encoder.layers.0.self_attn.in_proj_weight'  # example
]

print('\nCheckpoint inspection for a few head/backbone keys:')
for k in keys_of_interest:
    t = get_ckpt_tensor(k)
    if t is None:
        print('  MISSING:', k)
    else:
        print('  FOUND:  ', k, 'shape=', tuple(t.shape))

# Summarize how many keys look like bbox_head or cls
ckpt_key_list = list(ckpt_state.keys())
bbox_head_keys = [k for k in ckpt_key_list if 'bbox_head' in k or 'fc_cls' in k or 'fc_reg' in k]
print('\nCheckpoint contains %d keys mentioning bbox_head/fc_cls/fc_reg' % len(bbox_head_keys))
for k in bbox_head_keys[:80]:
    print('  ', k, tuple(ckpt_state[k].shape))

print('\nDone.')
