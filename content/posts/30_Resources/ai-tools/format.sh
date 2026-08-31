#!/usr/bin/env bash
# 将 LaTeX 数学定界符替换为 KaTeX / Markdown 风格：
#   \[ ... \]  →  $$ ... $$
#   \( ... \)  →  $ ... $
#
# 用法: ./format.sh <file|dir> [file|dir...]
# 目录会递归处理其中的 .md 文件。

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <file|dir> [file|dir...]" >&2
  exit 1
fi

# GNU sed: -i；BSD/macOS sed: -i ''
if sed --version >/dev/null 2>&1; then
  sed_inplace=(sed -i)
else
  sed_inplace=(sed -i '')
fi

format_file() {
  local f="$1"
  "${sed_inplace[@]}" \
    -e 's/\\\[/$$/g' \
    -e 's/\\\]/$$/g' \
    -e 's/\\(/$/g' \
    -e 's/\\)/$/g' \
    "$f"
  echo "Formatted: $f"
}

collect_files() {
  local path="$1"
  if [[ -f "$path" ]]; then
    printf '%s\n' "$path"
  elif [[ -d "$path" ]]; then
    find "$path" -type f -name '*.md' | sort
  else
    echo "Skip (not found): $path" >&2
  fi
}

for arg in "$@"; do
  while IFS= read -r f; do
    [[ -n "$f" ]] || continue
    format_file "$f"
  done < <(collect_files "$arg")
done
