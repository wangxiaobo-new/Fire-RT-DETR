#!/usr/bin/env bash
# Pull latest review / improvement feedback from the GitHub review repo
# (wangxiaobo-new/Fire-RT-DETR branch experiment/validation-audit) BEFORE every experiment.
# Works even when git fetch to github.com is slow/blocked: falls back to GitHub API + codeload tarball.
# New feedback is copied to revision/github_review/ so agents read it before designing/running experiments.
set -euo pipefail

OLD=/home/wxb/mamba-main
NEW=/home/wxb/Fire-RT-DETR
REPO=wangxiaobo-new/Fire-RT-DETR
BRANCH=experiment/validation-audit
MARKER="$OLD/.git/github_review_last_seen_sha"
LOG="$NEW/.git/review_pull.log"
mkdir -p "$NEW/.git" "$OLD/.git"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

head=""
fetch_ok=0
if timeout 10 git -C "$NEW" fetch -q origin "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" >/dev/null 2>&1; then
  head=$(git -C "$NEW" rev-parse "refs/remotes/origin/$BRANCH" 2>/dev/null || true)
  [ -n "$head" ] && fetch_ok=1
fi
if [ -z "$head" ]; then
  head=$(curl -s --max-time 10 -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/branches/$BRANCH" 2>/dev/null \
    | python3 -c "import sys,json; print(json.load(sys.stdin)['commit']['sha'])" 2>/dev/null || true)
fi
if [ -z "$head" ]; then
  log "WARN: cannot reach GitHub review repo; continue with cached feedback"
  exit 0
fi

last=""
[ -f "$MARKER" ] && last=$(cat "$MARKER" 2>/dev/null || true)
if [ "$last" = "$head" ]; then
  log "no new review commits since ${head:0:10}"
  exit 0
fi

if [ -z "$last" ]; then
  log "initializing review marker at ${head:0:10}"
else
  log "NEW review commits: ${last:0:10} -> ${head:0:10}"
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if ! curl -sL --max-time 30 "https://codeload.github.com/$REPO/tar.gz/refs/heads/$BRANCH" -o "$tmp/repo.tar.gz" 2>/dev/null; then
  log "WARN: failed to download review tarball; marker not advanced"
  exit 0
fi
mkdir -p "$tmp/src"
if ! tar -xzf "$tmp/repo.tar.gz" -C "$tmp/src" --strip-components=1 2>/dev/null; then
  log "WARN: failed to extract review tarball; marker not advanced"
  exit 0
fi

# If real git fetch worked, fast-forward/merge review commits into the local review repo when safe.
if [ "$fetch_ok" = "1" ] && [ -d "$NEW/.git" ]; then
  cd "$NEW"
  if [ -z "$(git status --porcelain)" ]; then
    if git merge-base --is-ancestor HEAD "refs/remotes/origin/$BRANCH" 2>/dev/null; then
      timeout 20 git merge --ff-only "refs/remotes/origin/$BRANCH" >>"$LOG" 2>&1 || true
    elif ! git merge-base --is-ancestor "refs/remotes/origin/$BRANCH" HEAD 2>/dev/null; then
      log "NOTE: local review repo and GitHub diverged; feedback files will still be synced, manual merge may be needed before push"
    fi
  fi
fi

# Sync reviewer-owned feedback files (do NOT overwrite research artefacts from old workspace)
for p in review AI_REVIEW_FEEDBACK.md; do
  if [ -e "$tmp/src/$p" ]; then
    if [ -d "$tmp/src/$p" ]; then
      mkdir -p "$NEW/$p"
      rsync -a "$tmp/src/$p/" "$NEW/$p/"
    else
      cp -a "$tmp/src/$p" "$NEW/$p"
    fi
  fi
done

# List files changed between last seen and new head (via API compare; best effort)
if [ -n "$last" ]; then
  curl -s --max-time 10 "https://api.github.com/repos/$REPO/compare/${last}...${head}" 2>/dev/null \
    | python3 -c "
import sys,json
try:
    d=json.load(sys.stdin)
    for f in d.get('files',[]): print(f\"{f.get('status','?')} {f.get('filename','?')}\")
    for c in d.get('commits',[]): print('COMMIT', c.get('sha','')[:10], c.get('commit',{}).get('message','').splitlines()[0][:120])
except Exception: pass
" > "$NEW/.git/review_changed_files.txt" || true
  if [ -s "$NEW/.git/review_changed_files.txt" ]; then
    log "changes since ${last:0:10}:"
    sed 's/^/  /' "$NEW/.git/review_changed_files.txt" | tee -a "$LOG"
  fi
fi

# Mirror feedback into old workspace so agents read it before experiments
mkdir -p "$OLD/revision/github_review"
if [ -d "$NEW/review" ]; then
  rsync -a --delete "$NEW/review/" "$OLD/revision/github_review/"
fi
for f in AI_REVIEW_FEEDBACK.md; do
  if [ -f "$NEW/$f" ]; then cp -a "$NEW/$f" "$OLD/revision/github_review/$f"; fi
done
if [ -d "$OLD/revision/github_review" ]; then
  for f in "$OLD/revision/github_review"/*; do
    [ -f "$f" ] || continue
    log "--- feedback file: $(basename "$f") (tail) ---"
    tail -60 "$f" | tee -a "$LOG"
  done
fi

echo "$head" > "$MARKER"
log "review sync done -> ${head:0:10}"
