"""
DEIM: DETR with Improved Matching for Fast Convergence
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
---------------------------------------------------------------------------------
Modified from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright (c) 2023 lyuwenyu. All Rights Reserved.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse

from engine.misc import dist_utils
from engine.core import YAMLConfig, yaml_utils
from engine.solver import TASKS

debug=False

if debug:
    import torch
    def custom_repr(self):
        return f'{{Tensor:{tuple(self.shape)}}} {original_repr(self)}'
    original_repr = torch.Tensor.__repr__
    torch.Tensor.__repr__ = custom_repr

def main(args, ) -> None:
    """main
    """
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)

    # 仅允许三种互斥模式之一：from_scratch / resume / tuning
    # 原先使用 all([...]) 可能造成歧义，改为明确判断同时存在时失败
    assert not (args.tuning and args.resume), \
        'Only support from_scratch or resume or tuning at one time'


    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items() \
        if k not in ['update', ] and v is not None})

    cfg = YAMLConfig(args.config, **update_dict)

    # 当以 tuning 或 resume 方式启动时，一般不再去下载/加载 backbone 的预训练权重
    # 但是如果用户通过 -u 明确覆盖了 HGNetv2.pretrained，则尊重用户设置
    user_overrode_pretrained = False
    if args.update:
        for u in args.update:
            # 允许用户写 -u HGNetv2.pretrained=False 或 HGNetv2.pretrained=True
            if 'HGNetv2.pretrained' in u:
                user_overrode_pretrained = True
                break

    if (args.resume or args.tuning) and 'HGNetv2' in cfg.yaml_cfg and not user_overrode_pretrained:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    # 将 resume/tuning 的 checkpoint 路径注入到 config 中，方便后续 solver 使用
    if args.resume:
        cfg.yaml_cfg['resume_checkpoint'] = args.resume
    if args.tuning:
        cfg.yaml_cfg['tuning_checkpoint'] = args.tuning

    print('cfg: ', cfg.__dict__)

    solver = TASKS[cfg.yaml_cfg['task']](cfg)

    if args.test_only:
        solver.val()
    else:
        solver.fit()

    dist_utils.cleanup()


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # priority 0
    parser.add_argument('-c', '--config', default='./configs/paper_v2/v2_full_seed0.yml', type=str, )#required=True
    parser.add_argument('-t', '--tuning', default=None, type=str, help='tuning from checkpoint')#从100epoch的checkpoint继续微调，默认路径为之前训练的模型最后一个checkpoint
    parser.add_argument('-r', '--resume',default=None, type=str,  help='resume from checkpoint')#断点续训
    parser.add_argument('-d', '--device', type=str,default=None, help='device',)
    parser.add_argument('--seed', type=int, default=None,help='exp reproducibility')
    parser.add_argument('--use-amp', action='store_true', help='auto mixed precision training')
    parser.add_argument('--output-dir', type=str, help='output directoy')
    parser.add_argument('--summary-dir', type=str, help='tensorboard summry')
    parser.add_argument('--test-only', action='store_true', default=False , help='only test the model')

    # priority 1
    parser.add_argument('-u', '--update', default=None,nargs='+', help='update yaml config')

    # env
    parser.add_argument('--print-method', type=str, default='builtin', help='print method')
    parser.add_argument('--print-rank', type=int, default=0, help='print rank id')

    parser.add_argument('--local-rank', type=int, help='local rank id')
    args = parser.parse_args()

    main(args)
