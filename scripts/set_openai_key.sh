#!/bin/bash
# Save the OpenAI API key in this project's .env (git-ignored, readable only by you).
# The key is typed (or pasted) without being shown, and is never printed, logged or passed as an
# argument to another program. Run again to replace it.
#   bash scripts/set_openai_key.sh
set -euo pipefail
cd "$(dirname "$0")/.."
git check-ignore -q .env || { echo "STOPPED: .env is not ignored by git here; nothing saved." >&2; exit 1; }
printf "Paste your OpenAI API key (it will not be shown) and press Enter: "
IFS= read -rs KEY
echo
KEY="${KEY//[[:space:]]/}"
case "$KEY" in
  sk-*) ;;
  *) unset KEY; echo "STOPPED: that does not look like an OpenAI key (they start with sk-); nothing saved." >&2; exit 1 ;;
esac
umask 077
touch .env
tmp="$(mktemp .env.XXXXXX)"
grep -v '^OPENAI_API_KEY=' .env > "$tmp" || true
printf 'OPENAI_API_KEY=%s\n' "$KEY" >> "$tmp"
unset KEY
mv "$tmp" .env
chmod 600 .env
echo "Saved in .env (git ignores it; only your user can read it)."
