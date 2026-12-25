"""Generate only on request, then review and commit in a local trial branch."""
from pathlib import Path
import argparse
import yaml
from validation_run import ROOT, plan

MODES = dict(a='off', b='aux', c='unsup', d='residual', e='full', m='mean', ap='off', dp='residual')


def make(group, seed):
    base = 'v2_dcca_r03_seed' + str(seed)
    cfg, _ = plan(base)
    name = 'v2_ai2_region_' + group + '_seed' + str(seed)
    cfg['output_dir'] = './outputs/paper_v2/' + name
    cfg['use_amp'] = False  # align explicitly with queue CLI default
    cfg['scaler']['enabled'] = False
    enc = cfg['HS3_HybridEncoder']
    assert enc['use_dcca'] and enc['dcca_ratio'] == [0.3, 0.3]
    assert cfg['train_dataloader']['collate_fn']['mixup_prob'] == 0
    enc.update(ai2_region=MODES[group], ai2_allpass=group in ('ap', 'dp'))
    if group not in ('a', 'ap', 'c'):
        cfg['DEIMCriterion']['weight_dict']['loss_region'] = 0.1
    return name, cfg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups', nargs='+', choices=list(MODES))
    parser.add_argument('--seeds', type=int, nargs='+', choices=[0, 1, 2], default=[0])
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    for group in args.groups:
        for seed in args.seeds:
            name, cfg = make(group, seed)
            path = ROOT / 'configs/paper_v2' / (name + '.yml')
            text = yaml.safe_dump(cfg, sort_keys=False)
            if args.write:
                if path.exists():
                    if yaml.safe_load(path.read_text(encoding='utf8')) != cfg:
                        raise ValueError('Refusing to overwrite ' + name)
                else:
                    with path.open('x', encoding='utf8') as f:
                        f.write(text)
                assert plan(name)[0] == cfg
            print(name, MODES[group], 'written/verified' if args.write else 'preview')
