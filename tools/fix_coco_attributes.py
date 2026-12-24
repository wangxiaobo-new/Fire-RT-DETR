#!/usr/bin/env python3
import json
import os
import time
from pathlib import Path

root = Path('/home/wxb/mamba-main/VMamba/imagedata')
modified = []

for p in root.rglob('*.json'):
    try:
        data = json.load(open(p, 'r', encoding='utf-8'))
    except Exception:
        continue
    changed = False
    # categories
    if 'categories' in data and isinstance(data['categories'], list):
        for c in data['categories']:
            if 'attributes' not in c:
                c['attributes'] = []
                changed = True
    # annotations
    if 'annotations' in data and isinstance(data['annotations'], list):
        for a in data['annotations']:
            if 'attributes' not in a:
                a['attributes'] = {}
                changed = True
    # images: ensure file_name not having leading folders 'images/' (optional)
    if 'images' in data and isinstance(data['images'], list):
        for img in data['images']:
            if 'file_name' in img and isinstance(img['file_name'], str) and img['file_name'].startswith('images/'):
                img['file_name'] = img['file_name'].split('images/',1)[1]
                changed = True
    if changed:
        bak = p.with_suffix(p.suffix + '.bak')
        # avoid overwriting existing bak
        if not bak.exists():
            open(bak, 'wb').write(open(p, 'rb').read())
        else:
            # make timestamped bak
            ts = int(time.time())
            open(p.with_name(p.stem + f'.bak.{ts}' + p.suffix), 'wb').write(open(p, 'rb').read())
        json.dump(data, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
        modified.append(str(p))

print('Modified files:')
for m in modified:
    print(' -', m)
print('Total modified:', len(modified))
