#!/bin/bash
# Quick check that the text-to-speech environment works: speaks 2 sample requests (one train, one test voice).
set -e
cd "$(dirname "$0")/../.."
mkdir -p /tmp/tt
cat > /tmp/tt/pairs.jsonl <<'EOF'
{"spoken": "um so basically can you like fix the get user function, it returns a five hundred error", "written": "Fix the `getUser` function.", "split": "train"}
{"spoken": "okay rename index dot ts to main dot ts please", "written": "Rename `index.ts` to `main.ts`.", "split": "test"}
EOF
PYTHONPATH=. ${TTS_PY:-/root/tts/bin/python} -m training.speak_dictation --pairs /tmp/tt/pairs.jsonl --out /tmp/tt 2>&1 | grep -vi warn | tail -3
cat /tmp/tt/train.jsonl /tmp/tt/test.jsonl | cut -c1-240
