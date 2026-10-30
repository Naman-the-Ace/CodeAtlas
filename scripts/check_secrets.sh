#!/usr/bin/env bash
# Secret scanner ï¿½ runs in CI to block accidental key commits.
# Fails (exit 1) if any staged file contains a likely API key pattern.
set -euo pipefail

PATTERNS=(
  "sk-[A-Za-z0-9]{20,}"
  "ANTHROPIC_API_KEY\s*=\s*['\"][A-Za-z0-9]"
  "AIza[A-Za-z0-9]{35}"
)

FOUND=0
for f in ; do
  for pat in ""; do
    if grep -qP "" "" 2>/dev/null; then
      echo "BLOCKED: potential secret in  (pattern: )"
      FOUND=1
    fi
  done
done

if [  -eq 1 ]; then
  echo "Remove secrets and re-stage. Use .env (gitignored) for keys."
  exit 1
fi
echo "Secret scan passed."