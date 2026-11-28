#!/bin/bash
# The whole training run on the cloud GPU server, start to finish, with no one watching:
#   install -> download model + data -> write and speak coding dictation -> test the base model
#   -> pick the fastest batch size -> train until the deadline -> test the new model -> upload -> destroy the server.
# Every step can be re-run: finished steps are skipped, and a step that is already running is waited for.
# Whatever happens (success or failure), the server is destroyed at the end.
#
#   CAP_END=<unix time> setsid -f bash training/cloud/run.sh > run.log 2>&1
set -u
cd "$(dirname "$0")/../.."
export WORK=$(pwd) PYTHONPATH=$(pwd) HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
OUT=runs/stevox; mkdir -p $OUT data models
L=$OUT/pipeline.log
NOTIFY="python3 training/cloud/notify.py"
TTS_PY=${TTS_PY:-/root/tts/bin/python}   # Kokoro needs Python <= 3.12: its own environment
export HF_TOKEN=$(python3 -c "import sys; sys.path.insert(0,'training/cloud'); import notify; print(notify.secret('HF_TOKEN'))")
CAP_END=${CAP_END:?set CAP_END (unix time when the server must be gone)}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
mail() { $NOTIFY email "$1" "${2:-$L}" >/dev/null 2>&1 || true; }
left_min() { echo $(( (CAP_END - $(date +%s)) / 60 )); }
upload_logs() {
  python3 - <<PYEOF >> $L 2>&1 || true
from huggingface_hub import HfApi; import os
a = HfApi(token=os.environ["HF_TOKEN"]); r = "Shreesha/stevox-training-logs"
a.create_repo(r, private=True, exist_ok=True)
a.upload_folder(folder_path="$OUT", repo_id=r, path_in_repo="run-$(date -u +%m%d)",
                allow_patterns=["*.log", "*.jsonl", "*.json", "*.md"])
print("logs uploaded to", r)
PYEOF
}
FINISHED=0
finish() {
  [ $FINISHED = 1 ] && return; FINISHED=1
  say "pipeline end (exit $1), $(left_min) min before the cap"
  upload_logs
  mail "run finished (exit $1)" $L
  [ "${KEEP_SERVER:-0}" = 1 ] || $NOTIFY destroy "pipeline finished (exit $1)" >> $L 2>&1
}
fail() {
  say "FAILED: $1"
  if [ -d $OUT/best ] || [ -d $OUT/last ]; then   # keep the work: upload the adapter privately
    D=$OUT/best; [ -d $D ] || D=$OUT/last
    python3 - <<EOF >> $L 2>&1
from huggingface_hub import HfApi; import os
a = HfApi(token=os.environ["HF_TOKEN"]); r = "Shreesha/stevox-gemma4-e2b-partial"
a.create_repo(r, private=True, exist_ok=True); a.upload_folder(folder_path="$D", repo_id=r)
print("partial adapter uploaded to", r)
EOF
  fi
  mail "FAILED at $1" "${2:-$L}"
  finish 1; exit 1
}
trap 'finish 0' EXIT

say "start on $(hostname), $(left_min) min until the cap"
python3 -c "import torch;print('torch',torch.__version__,'| gpu',torch.cuda.get_device_name(0))" >> $L 2>&1 || fail "no GPU torch"

# ---------- 1. install (main environment + a Python 3.12 environment for the voices)
command -v espeak-ng >/dev/null || (apt-get update -qq && apt-get install -y -qq espeak-ng) >> $OUT/apt.log 2>&1
python3 -c "import transformers, peft, jiwer, sacrebleu, matplotlib" 2>/dev/null \
  || pip install -q -r training/requirements.txt >> $OUT/pip.log 2>&1 || fail "pip install" $OUT/pip.log
if ! $TTS_PY -c "import kokoro, torch; assert torch.cuda.is_available()" 2>/dev/null; then
  (pip install -q uv && uv venv -q -p 3.12 /root/tts \
   && VIRTUAL_ENV=/root/tts uv pip install -q torch --index-url https://download.pytorch.org/whl/rocm6.4 \
   && VIRTUAL_ENV=/root/tts uv pip install -q -r training/requirements-tts.txt \
   && V=$($TTS_PY -c "import spacy;print(spacy.about.__version__.rsplit('.',1)[0])") \
   && VIRTUAL_ENV=/root/tts uv pip install -q "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-$V.0/en_core_web_sm-$V.0-py3-none-any.whl") \
   >> $OUT/tts_env.log 2>&1 || fail "voice environment" $OUT/tts_env.log
fi

# ---------- 2. downloads + data that can run at the same time
dl() { python3 -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='models/$2')"; }
[ -f models/gemma-4-E2B-it/config.json ] || dl google/gemma-4-E2B-it gemma-4-E2B-it >> $L 2>&1 || fail "download Gemma 4 E2B"
if [ ! -s data/speech/train.jsonl ] && ! pgrep -f "[t]raining.prepare_speech --out data/speech " >/dev/null; then
  python3 -m training.prepare_speech --out data/speech --train ${N_SPEECH:-120000} --test 300 --minutes ${SPEECH_MIN:-110} \
    > $OUT/speech.log 2>&1 &
fi
[ -f ste_dictionary.csv ] || (pip install -q biz-dfch-ste100vocab && python3 tools/import_ste_vocab.py --auto) > $OUT/ste.log 2>&1 \
  || say "STE dictionary skipped"

# ---------- 3. coding dictation: written by Gemma 4 31B, spoken by Kokoro voices
if pgrep -f "[t]raining.make_dictation --out data/dictation " >/dev/null; then
  say "waiting for the running make_dictation"
  while pgrep -f "[t]raining.make_dictation --out data/dictation " >/dev/null; do sleep 30; done
elif [ ! -s data/dictation/pairs.jsonl ]; then
  [ -f models/gemma-4-31B-it/config.json ] || dl google/gemma-4-31B-it gemma-4-31B-it >> $OUT/dl31.log 2>&1 || fail "download Gemma 4 31B" $OUT/dl31.log
  python3 -m training.make_dictation --out data/dictation --minutes ${DICT_MIN:-90} > $OUT/dictation.log 2>&1 \
    || fail "make_dictation" $OUT/dictation.log
fi
say "dictation pairs: $(wc -l < data/dictation/pairs.jsonl)"
rm -rf models/gemma-4-31B-it
if [ ! -s data/dictation/train.jsonl ]; then
  N=${TTS_SHARDS:-6}; PIDS=""
  for i in $(seq 0 $((N-1))); do
    $TTS_PY -m training.speak_dictation --pairs data/dictation/pairs.jsonl --out data/dictation --shard $i/$N \
      > $OUT/speak.$i.log 2>&1 &
    PIDS="$PIDS $!"
  done
  wait $PIDS
  for s in train test; do cat data/dictation/$s.part*.jsonl > data/dictation/$s.jsonl 2>/dev/null; done
  [ -s data/dictation/train.jsonl ] || fail "speak_dictation" $OUT/speak.0.log
fi
say "spoken: train $(wc -l < data/dictation/train.jsonl), test $(wc -l < data/dictation/test.jsonl)"
while pgrep -f "[t]raining.prepare_speech --out data/speech " >/dev/null; do sleep 30; done
[ -s data/speech/train.jsonl ] || fail "prepare_speech" $OUT/speech.log
say "$(grep '^train:' $OUT/speech.log | tail -1)"
mail "data ready" $L

# ---------- 4. test the original model first (so the improvement can be proven)
T0=$(date +%s)
[ -s $OUT/eval_base.json ] || python3 -m training.evaluate --out $OUT/eval_base.json > $OUT/eval_base.log 2>&1 \
  || fail "baseline eval" $OUT/eval_base.log
EVAL_MIN=$(( ($(date +%s) - T0) / 60 + 1 ))
say "base ($EVAL_MIN min): $(grep '^average' $OUT/eval_base.log)"

# ---------- 5. pick the fastest batch setup that fits in GPU memory (short test runs), then train
BEST=""; BEST_RATE=0; mkdir -p $OUT/bench
for cfg in "32 --no-ckpt" "16 --no-ckpt" "32" "16" "8"; do
  set -- $cfg; tag="m$1${2:+-nockpt}"
  rm -rf $OUT/bench/$tag
  if python3 -m training.train --out $OUT/bench/$tag --smoke --micro $1 --accum 1 ${2:-} > $OUT/bench/$tag.log 2>&1 || \
     grep -q '"step": 20' $OUT/bench/$tag/train_log.jsonl 2>/dev/null; then
    rate=$(python3 -c "import json;e=[json.loads(l) for l in open('$OUT/bench/$tag/train_log.jsonl') if '\"step\"' in l and 'loss' in l];a,b=e[9],e[-1];print(int($1*(b['step']-a['step'])/max(1e-6,(b['sec_per_step']*b['step']-a['sec_per_step']*a['step']))*3600))" 2>/dev/null || echo 0)
    say "batch test $tag: $rate clips/hour"
    [ "$rate" -gt "$BEST_RATE" ] && { BEST_RATE=$rate; BEST="$cfg"; }
  else
    say "batch test $tag: does not fit"
  fi
done
[ -n "$BEST" ] || fail "no batch size fits" $L
set -- $BEST; MICRO=$1; ACCUM=$(( 32 / MICRO )); [ $ACCUM -ge 1 ] || ACCUM=1
say "training with micro-batch $MICRO x accumulation $ACCUM ${2:-} ($BEST_RATE clips/hour)"
RESERVE_MIN=$(( EVAL_MIN + ${PUBLISH_MIN:-40} ))   # tuned eval + merge + upload + safety margin
DEADLINE=$(python3 -c "import datetime as d;print(d.datetime.fromtimestamp($CAP_END - $RESERVE_MIN*60, d.timezone.utc).isoformat())")
mail "training started, stops at $DEADLINE" $L
python3 -m training.train --out $OUT --deadline "$DEADLINE" --micro $MICRO --accum $ACCUM ${2:-} --epochs ${EPOCHS:-3} \
  > $OUT/train.log 2>&1 || fail "training" $OUT/train.log
say "train: $(grep val_final $OUT/train_log.jsonl)"

# ---------- 6. test the new model, compare, upload
AD=$OUT/best; [ -d $AD ] || AD=$OUT/final
python3 -m training.evaluate --adapter $AD --out $OUT/eval_tuned.json > $OUT/eval_tuned.log 2>&1 || fail "tuned eval" $OUT/eval_tuned.log
say "tuned: $(grep '^average' $OUT/eval_tuned.log)"
python3 -m training.publish --run $OUT --adapter $AD > $OUT/publish.log 2>&1 || fail "publish" $OUT/publish.log
say "published: $(cat $OUT/PUBLISHED.json)"
mail "DONE: $(cat $OUT/PUBLISHED.json)" $OUT/RESULTS.md
