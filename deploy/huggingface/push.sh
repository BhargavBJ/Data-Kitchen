#!/bin/sh
# Send the committed code to a Hugging Face Space, with the Space's own README card.
# Usage: deploy/huggingface/push.sh https://huggingface.co/spaces/<you>/<space>
# Git will ask for your username and a Hugging Face access token (with write access) as the password.
set -e
[ -n "$1" ] || { echo "Usage: $0 https://huggingface.co/spaces/<you>/<space>"; exit 1; }
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$root" archive HEAD | tar -x -C "$tmp"     # committed files only: never .env or anything untracked
cp "$root/deploy/huggingface/README.md" "$tmp/README.md"
cd "$tmp"
git init -q -b main
git add -A
git -c user.name=deploy -c user.email=deploy@localhost commit -q -m "Deploy Data Kitchen"
git push --force "$1" main
