#!/usr/bin/env bash
# Pull latest review / improvement feedback from GitHub (wangxiaobo-new/Fire-RT-DETR)
# BEFORE every experiment. Scans ALL remote branches (experiment/validation-audit,
# experiment/ai2-dhf-controls, experiment/ai2-recall, experiment/ai2-dcca-region, ...)
# and mirrors reviewer docs (AI2_*.md/txt, review/, AI_REVIEW_FEEDBACK.md) into
# revision/github_review/<branch-slug>/ so agents read new suggestions first.
# Works with git-over-SSH/443; falls back to GitHub API + codeload tarball if git fetch fails.
set -euo pipefail

OLD=/home/wxb/mamba-main
NEW=/home/wxb/Fire-RT-DETR
REPO=wangxiaobo-new/Fire-RT-DETR
SEEN_DIR="$OLD/.git/github_review_seen"
MIRROR="$OLD/revision/github_review"
LOG="$NEW/.git/review_pull.log"
mkdir -p "$NEW/.git" "$OLD/.git" "$SEEN_DIR" "$MIRROR"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

fetch_ok=0
if timeout 15 git -C "$NEW" fetch -q origin '+refs/heads/*:refs/remotes/origin/*' >/dev/null 2>&1; then
  fetch_ok=1
fi

# Build "branch<TAB>sha" list
branches_file=$(mktemp)
trap 'rm -f "$branches_file"' EXIT
if [ "$fetch_ok" = "1" ]; then
  git -C "$NEW" for-each-ref --format='%(refname:short) %(objectname)' refs/remotes/origin \
    | awk -v prefix="origin/" '$1 ~ /^origin\/(experiment\/|main$)/ {b=$1; sub(prefix,"",b); print b "\t" $2}' > "$branches_file"
else
  curl -s --max-time 12 -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/branches?per_page=100" 2>/dev/null \
    | python3 -c "
import sys,json
try:
    d=json.load(sys.stdin)
    for b in d:
        n=b.get('name','')
        if n.startswith('experiment/') or n=='main':
            print(n+'\t'+b.get('commit',{}).get('sha',''))
except Exception: pass
" > "$branches_file" || true
fi

if [ ! -s "$branches_file" ]; then
  log "WARN: cannot enumerate GitHub review branches; continue with cached feedback"
  exit 0
fi

new_any=0
while IFS=$'\t' read -r branch head; do
  [ -n "$branch" ] && [ -n "$head" ] || continue
  slug=$(echo "$branch" | sed 's#[^A-Za-z0-9._-]#_#g')
  marker="$SEEN_DIR/$slug"
  last=""
  [ -f "$marker" ] && last=$(cat "$marker" 2>/dev/null || true)

  mirrored_dir="$MIRROR/$slug"
  if [ "$last" = "$head" ] && [ -d "$mirrored_dir" ]; then
    continue
  fi
  new_any=1
  if [ -z "$last" ]; then
    log "=== branch $branch @ ${head:0:10} (initial mirror) ==="
  else
    log "=== NEW commits on $branch: ${last:0:10} -> ${head:0:10} ==="
    if [ "$fetch_ok" = "1" ]; then
      git -C "$NEW" log --oneline "${last}..${head}" 2>/dev/null | sed 's/^/  COMMIT /' | tee -a "$LOG" || true
      git -C "$NEW" diff --name-status "${last}..${head}" 2>/dev/null | head -60 | sed 's/^/  /' | tee -a "$LOG" || true
    else
      curl -s --max-time 10 "https://api.github.com/repos/$REPO/compare/${last}...${head}" 2>/dev/null \
        | python3 -c "
import sys,json
try:
    d=json.load(sys.stdin)
    for c in d.get('commits',[]): print('  COMMIT', c.get('sha','')[:10], c.get('commit',{}).get('message','').splitlines()[0][:120])
    for f in d.get('files',[]): print('  ', f.get('status','?'), f.get('filename','?'))
except Exception: pass
" | tee -a "$LOG" || true
    fi
  fi

  # Mirror reviewer-owned docs. If git fetch worked use git objects; else use codeload tarball.
  mkdir -p "$mirrored_dir"
  if [ "$fetch_ok" = "1" ]; then
    git -C "$NEW" ls-tree -r --name-only "refs/remotes/origin/$branch" 2>/dev/null \
      | grep -E '^(review/|AI2_[^/]+\.(md|txt)$|AI_REVIEW_FEEDBACK\.md$)' > /tmp/review_files_$$ || true
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      if echo "$f" | grep -qE "AI2_"; then
        # AI2 handoff docs: only mirror the latest docs at root of branch
        out="$mirrored_dir/$(basename "$f")"
      else
        out="$mirrored_dir/$f"
      fi
      mkdir -p "$(dirname "$out")"
      git -C "$NEW" show "refs/remotes/origin/$branch:$f" > "$out" 2>/dev/null || true
      if [ -s "$out" ]; then
        log "--- mirrored $branch:$f -> ${out#$OLD/} ---"
        head -40 "$out" | tee -a "$LOG" || true
      fi
    done < /tmp/review_files_$$
    rm -f /tmp/review_files_$$
  else
    tmp=$(mktemp -d)
    if curl -sL --max-time 30 "https://codeload.github.com/$REPO/tar.gz/refs/heads/$branch" -o "$tmp/b.tar.gz" 2>/dev/null \
       && mkdir -p "$tmp/src" && tar -xzf "$tmp/b.tar.gz" -C "$tmp/src" --strip-components=1 2>/dev/null; then
      (cd "$tmp/src" && find . -maxdepth 3 -type f \( -path './review/*' -o -name 'AI2_*.md' -o -name 'AI2_*.txt' -o -name 'AI_REVIEW_FEEDBACK.md' \) | sed 's#^\./##') > /tmp/review_files_$$ || true
      while IFS= read -r f; do
        [ -n "$f" ] || continue
        out="$mirrored_dir/$(basename "$f" 2>/dev/null || echo "$f")"
        case "$f" in review/*|AI_REVIEW_FEEDBACK.md) out="$mirrored_dir/$f";; esac
        mkdir -p "$(dirname "$out")"
        cp -a "$tmp/src/$f" "$out" 2>/dev/null || true
        if [ -s "$out" ]; then
          log "--- mirrored $branch:$f -> ${out#$OLD/} ---"
          head -40 "$out" | tee -a "$LOG" || true
        fi
      done < /tmp/review_files_$$
      rm -f /tmp/review_files_$$
    fi
    rm -rf "$tmp"
  fi
  echo "$head" > "$marker"
done < "$branches_file"

if [ "$new_any" = "0" ]; then
  log "no new review branch commits"
fi
log "review branch scan done"
