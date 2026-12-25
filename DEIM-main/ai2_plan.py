"""AI2: materialize named, validation-only controls before committing and running."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent / 'configs/paper_v2'
MODES = ('c0', 'self', 'uniform', 'attnres', 'centermean', 'center')


def build(mode, seed):
    if mode not in MODES or seed not in range(3):
        raise ValueError((mode, seed))
    source = 'v2_dcca_mal_seed0' if mode == 'c0' else 'v2_dhf_attnres_nocoordatt_seed0'
    cfg = yaml.safe_load((ROOT / (source + '.yml')).read_text(encoding='utf8'))
    enc = cfg['HS3_HybridEncoder']
    assert enc['use_dcca'] and enc['dcca_ratio'] == [0.2, 0.2]
    assert cfg['DEIMCriterion']['losses'] == ['mal', 'boxes'] and cfg['DEIMCriterion']['gamma'] == 2
    if mode != 'c0':
        b = cfg['PResNet_dense']
        assert b['dense_memory_mode'] == 'replace' and not b['dense_use_coordatt']
        if mode != 'attnres':
            b['dense_fusion_mode'] = 'ai2_' + mode
    name = f'v2_ai2_{mode}_seed{seed}'
    cfg.update(use_amp=False, output_dir='./outputs/paper_v2/' + name)
    return ROOT / (name + '.yml'), '# AI2 independent validation proposal; not a result.\n' + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


if __name__ == '__main__':
    print('AI2 archived: no new training. See experiment/ai2-recall@02782d9.')
    for mode in MODES:
        for seed in range(3):
            path, text = build(mode, seed)
            if path.exists():
                if yaml.safe_load(path.read_text(encoding='utf8')) != yaml.safe_load(text):
                    raise FileExistsError(path)
            else:
                with path.open('x', encoding='utf8') as f:
                    f.write(text)
            print(path.stem)
