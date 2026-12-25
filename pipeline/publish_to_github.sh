#!/usr/bin/env bash
# Publish the research workspace (committed HEAD only) to the public review repo
# /home/wxb/Fire-RT-DETR branch experiment/validation-audit, then push if ahead.
# Safe to run repeatedly (flock + last-synced-HEAD stamp).
set -euo pipefail

OLD=/home/wxb/mamba-main
NEW=/home/wxb/Fire-RT-DETR
LOG="$NEW/.git/sync.log"
mkdir -p "$NEW/.git"
exec 9>"$NEW/.git/sync.lock"
flock -n 9 || exit 0

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

[ -d "$NEW/.git" ] || { log "new repo missing"; exit 0; }

old_head=$(git -C "$OLD" rev-parse HEAD)
last=""
[ -f "$NEW/.git/sync_last_old_head" ] && last=$(cat "$NEW/.git/sync_last_old_head")

if [ "$old_head" != "$last" ]; then
  log "sync old HEAD ${old_head:0:10}"
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  git -C "$OLD" archive HEAD \
    CLAUDE.md PROJECT_STRUCTURE.md AI_REVIEW_GUIDE.md docs idea-stage revision experiments pipeline scripts tools \
    DEIM-main/attenres DEIM-main/backbone_dense_history_coordatt_sum_0602.md \
    DEIM-main/engine DEIM-main/tests/test_freeze_utils.py 2>/dev/null | tar -x -C "$tmp" || true

  for p in CLAUDE.md PROJECT_STRUCTURE.md AI_REVIEW_GUIDE.md docs idea-stage revision experiments pipeline scripts tools \
           DEIM-main/attenres DEIM-main/backbone_dense_history_coordatt_sum_0602.md DEIM-main/engine; do
    [ -e "$tmp/$p" ] || continue
    mkdir -p "$NEW/$(dirname "$p")"
    if [ -d "$tmp/$p" ]; then
      rsync -a --delete "$tmp/$p/" "$NEW/$p/"
    else
      cp -a "$tmp/$p" "$NEW/$p"
    fi
  done
  if [ -f "$tmp/DEIM-main/tests/test_freeze_utils.py" ]; then
    mkdir -p "$NEW/DEIM-main/tests"
    cp -a "$tmp/DEIM-main/tests/test_freeze_utils.py" "$NEW/DEIM-main/tests/test_freeze_utils.py"
  fi

  # Portable paper_v2 configs: only v2_*_seedN.yml; convert abs data paths to ./data/clean_split_v2
  python3 - "$tmp" "$NEW" <<'PY'
import re, sys
from pathlib import Path
tmp, new = Path(sys.argv[1]), Path(sys.argv[2])
src = tmp / 'DEIM-main/configs/paper_v2'
if src.exists():
    dst = new / 'DEIM-main/configs/paper_v2'
    dst.mkdir(parents=True, exist_ok=True)
    old = '/home/wxb/mamba-main/VMamba/imagedata/clean_split_v2'
    for p in src.glob('v2_*.yml'):
        if not re.fullmatch(r'v2_[a-z0-9_]+_seed\d+\.yml', p.name):
            continue
        s = p.read_text(encoding='utf-8').replace(old, './data/clean_split_v2')
        if 'Public snapshot' not in s:
            lines = s.splitlines()
            lines.insert(2, '# Public snapshot: dataset paths are relative to DEIM-main.')
            s = '\n'.join(lines) + '\n'
        (dst / p.name).write_text(s, encoding='utf-8')
PY

  # Sync train.py code while preserving the portable default config line from the review repo
  python3 - "$OLD" "$NEW" <<'PY'
import re, subprocess, sys
from pathlib import Path
old, new = sys.argv[1], sys.argv[2]
try:
    old_t = subprocess.check_output(['git', '-C', old, 'show', 'HEAD:DEIM-main/train.py']).decode()
except Exception:
    sys.exit(0)
np = Path(new) / 'DEIM-main/train.py'
if np.exists():
    new_t = np.read_text(encoding='utf-8')
    m = re.search(r"parser\.add_argument\('-c', '--config', default=.*", new_t)
    if m:
        old_t = re.sub(r"parser\.add_argument\('-c', '--config', default=.*", m.group(0), old_t, count=1)
np.write_text(old_t, encoding='utf-8')
PY

  cd "$NEW"
  git add -A
  if ! git diff --cached --quiet; then
    git -c user.name="Claude Code" -c user.email="noreply@anthropic.com" commit \
      -m "chore(sync): publish research workspace update ${old_head:0:10}" \
      -m "Auto-synced from /home/wxb/mamba-main HEAD ${old_head} for AI review." \
      -m "Co-Authored-By: Claude Code <noreply@anthropic.com>" >>"$LOG" 2>&1 || true
  fi
  echo "$old_head" > "$NEW/.git/sync_last_old_head"
fi

cd "$NEW"
if git status -sb | grep -q '\[ahead'; then
  log "push attempt"
  if AUTO_PUSH_SKIP=1 GIT_TERMINAL_PROMPT=0 timeout 30 git push origin HEAD:experiment/validation-audit >>"$LOG" 2>&1; then
    log "push ok"
    git rev-parse HEAD > "$OLD/.git/github_review_last_seen_sha" 2>/dev/null || true
  else
    log "push failed (auth?)"
  fi
fi
