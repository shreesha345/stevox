#!/bin/bash
# The whole training run on the cloud GPU server, start to finish, with no one watching:
#   install -> download model + data -> write and speak coding dictation -> test the base model
#   -> 20-step check -> train until the deadline -> test the new model -> upload -> destroy the server.
# Every stage emails a short note. Whatever happens (success or failure), the server is destroyed at the end.
#
#   CAP_END=<unix time> nohup bash training/cloud/run.sh > run.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
export WORK=$(pwd) PYTHONPATH=$(pwd) HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
OUT=runs/stevox; mkdir -p $OUT data models
L=$OUT/pipeline.log
NOTIFY="python3 training/cloud/notify.py"
export HF_TOKEN=$(python3 -c "import sys; sys.path.insert(0,'training/cloud'); import notify; print(notify.secret('HF_TOKEN'))")
CAP_END=${CAP_END:?set CAP_END (unix time when the server must be gone)}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
mail() { $NOTIFY email "$1" "${2:-$L}" >/dev/null 2>&1 || true; }
left_min() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
FINISHED=0
finish() {
  [ $FINISHED = 1 ] && return; FINISHED=1
  say "pipeline end (exit $1), $(left_min) min before the cap"
  mail "run finished (exit $1)" $L
  $NOTIFY destroy "pipeline finished (exit $1)" >> $L 2>&1
}
fail() {
  say "FAILED: $1"
  if [ -d $OUT/best ] || [ -d $OUT/last ]; then   # keep the work: upload the adapter privately
    D=$OUT/best; [ -d $D ] || D=$OUT/last
    python3 - <<EOF >> $L 2>&1
from huggingface_hub import HfApi; import os
a = HfApi(token=os.environ["HF_TOKEN"]); r = "Shreesha/stevox-gemma4-e2b-partial"
a.create_repo(r, private=True, exist_ok=True); a.upload_folder(folder_path="$D", repo_id=r)
for f in ("$L", "$OUT/train_log.jsonl"):
    if os.path.exists(f): a.upload_file(path_or_fileobj=f, path_in_repo=os.path.basename(f), repo_id=r)
print("partial adapter uploaded to", r)
EOF
  fi
  mail "FAILED at $1" "${2:-$L}"
  finish 1; exit 1
}
trap 'finish 0' EXIT

say "start on $(hostname), $(left_min) min until the cap"
python3 -c "import torch;print('torch',torch.__version__,'| gpu',torch.cuda.get_device_name(0))" >> $L 2>&1 || fail "no GPU torch"

# ---------- 1. install
(apt-get install -y -qq espeak-ng >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq espeak-ng)) >> $OUT/apt.log 2>&1
pip install -q -r training/requirements.txt >> $OUT/pip.log 2>&1 || fail "pip install" $OUT/pip.log
mail "started: $(python3 -c 'import torch;print(torch.cuda.get_device_name(0))')" $L

# ---------- 2. downloads (big model in the background while data is prepared)
dl() { python3 -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='models/$2')"; }
dl google/gemma-4-E2B-it gemma-4-E2B-it >> $L 2>&1 || fail "download Gemma 4 E2B"
dl google/gemma-4-31B-it gemma-4-31B-it >> $OUT/dl31.log 2>&1 &
P31=$!
python3 -m training.prepare_speech --out data/speech --train ${N_SPEECH:-30000} --test 300 > $OUT/speech.log 2>&1 &
PSP=$!
(pip install -q biz-dfch-ste100vocab && python3 tools/import_ste_vocab.py --auto) > $OUT/ste.log 2>&1 || say "STE dictionary skipped"

# ---------- 3. coding dictation: written by Gemma 4 31B, spoken by Kokoro voices
wait $P31 || fail "download Gemma 4 31B" $OUT/dl31.log
python3 -m training.make_dictation --out data/dictation --minutes ${DICT_MIN:-70} > $OUT/dictation.log 2>&1 \
  || fail "make_dictation" $OUT/dictation.log
say "dictation pairs: $(wc -l < data/dictation/pairs.jsonl)"
rm -rf models/gemma-4-31B-it
python3 -m training.speak_dictation --pairs data/dictation/pairs.jsonl --out data/dictation > $OUT/speak.log 2>&1 \
  || fail "speak_dictation" $OUT/speak.log
say "$(tail -1 $OUT/speak.log)"
wait $PSP || fail "prepare_speech" $OUT/speech.log
say "$(tail -1 $OUT/speech.log)"
mail "data ready" $L

# ---------- 4. test the base model first (so the improvement can be proven)
python3 -m training.evaluate --out $OUT/eval_base.json > $OUT/eval_base.log 2>&1 || fail "baseline eval" $OUT/eval_base.log
say "base: $(grep '^average' $OUT/eval_base.log)"

# ---------- 5. 20-step check, then the real training until the deadline
python3 -m training.train --out $OUT/smoke --smoke > $OUT/smoke.log 2>&1 || fail "smoke training" $OUT/smoke.log
say "smoke: $(grep '"step": 20' $OUT/smoke/train_log.jsonl)"
RESERVE_MIN=${RESERVE_MIN:-95}   # tuned eval + merge + upload + safety margin
DEADLINE=$(python3 -c "import datetime as d;print(d.datetime.fromtimestamp($CAP_END - $RESERVE_MIN*60, d.timezone.utc).isoformat())")
mail "training started, stops at $DEADLINE" $L
python3 -m training.train --out $OUT --deadline "$DEADLINE" > $OUT/train.log 2>&1 || fail "training" $OUT/train.log
say "train: $(grep val_final $OUT/train_log.jsonl)"

# ---------- 6. test the new model, compare, upload
AD=$OUT/best; [ -d $AD ] || AD=$OUT/final
python3 -m training.evaluate --adapter $AD --out $OUT/eval_tuned.json > $OUT/eval_tuned.log 2>&1 || fail "tuned eval" $OUT/eval_tuned.log
say "tuned: $(grep '^average' $OUT/eval_tuned.log)"
python3 -m training.publish --run $OUT --adapter $AD > $OUT/publish.log 2>&1 || fail "publish" $OUT/publish.log
say "published: $(cat $OUT/PUBLISHED.json)"
mail "DONE: $(cat $OUT/PUBLISHED.json)" $OUT/RESULTS.md
