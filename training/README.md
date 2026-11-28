# Training: teaching the model to hear every voice level

This folder holds everything used to fine-tune stevox's model. It is written so anyone can follow it.

## What we want the model to learn

stevox listens to you and writes text. We want two things from the same audio:

1. **An exact transcript.** Every word you said, correctly spelled, even when you **whisper**, speak very quietly,
   are in a noisy room, or shout.
2. **A clear instruction.** The short, direct sentence your coding agent should get, in
   [ASD-STE100 Simplified Technical English](https://www.asd-ste100.org/) style. No filler, no buzzwords, and when you
   corrected yourself, only the version you meant.

The original Gemma 4 E2B model is already good at normal speech. It makes more mistakes on quiet or noisy audio
("parse config" becomes "parsecanfig"), and it was never taught our instruction style. Fine-tuning fixes this.

## The steps, in plain words

| Step | What happens | Script |
|---|---|---|
| 1. Real speech | Download up to 120,000 clips (~200 hours) of real English speech with correct transcripts: people reading books (LibriTTS-R) and politicians speaking with many accents (VoxPopuli). | `prepare_speech.py` |
| 2. Coding requests | No dataset exists of "messy spoken coding request → clean instruction", so a large model (Gemma 4 31B) writes about 20,000 of them in 90 minutes. They cover 40 tech stacks, 30 kinds of tasks and 10 speaking styles (rambling, changing your mind, buzzwords...). | `make_dictation.py` |
| 3. Give them voices | A text-to-speech model (Kokoro) reads each request aloud with one of 24 voices (American and British, men and women) at different speeds. 6 copies run at once on the GPU. | `speak_dictation.py` |
| 4. Every volume | Each time a clip is used, it is changed at random to sound **whispered, very quiet, quiet, noisy, phone-like or shouted**. Then it goes through the exact same volume normalizer the app uses, so the model learns on what the app really sends it. | `augment.py` |
| 5. Test the original model | Measure the original model first, so we can prove the improvement. | `evaluate.py` |
| 6. Train | **LoRA** fine-tuning: we add small extra weights (27M, about 0.5% of the model) to the text layers and the audio encoder, and train only those. The original model stays frozen. The model is graded only on its answer, not on the prompt. Before training, short test runs pick the fastest batch size that fits in the GPU's 192 GB. Clips of similar length are batched together so little time is wasted on padding. | `train.py` |
| 7. Test the new model | The same test as step 5, on the same clips. | `evaluate.py` |
| 8. Publish | Merge the extra weights into the model and upload it to Hugging Face with before/after charts and example outputs. Three versions: full weights, **int4 weights for running locally** on an 8 GB GPU, and the small adapter. The model goes public **only if it beats the original**. | `publish.py`, `charts.py` |

## How a training example looks

The model sees exactly what the app sends it: the same system prompt, the same audio processing and the same
wording (shared code in `stevox/prompts.py` and `stevox/pipeline.py`).

```
system:    You convert a developer's spoken request into a written instruction ...   (the app's real prompt)
user:      <audio: "um so basically the parse config thing breaks with the verbose flag, no wait, quiet flag">
           Convert this spoken request into the written instruction.
answer:    Fix the `parseConfig` function. Check the `quiet` flag.        <- only this part is graded
```

For the transcript task the prompt asks for the words instead, and the answer is the exact words that were spoken.

## Keeping the test honest

* The test clips come from **speakers who never appear in training**, plus an accented-English test set.
* The coding requests in the test are spoken by **4 voices that are never used in training**.
* Both models get the **same audio** for each test condition (same noise, same whisper).
* The 5 clips in `eval/` were used to tune the app's prompt, so they are **not** used here.

## What the scores mean

| Score | Meaning | Better is |
|---|---|---|
| WER (word error rate) | Share of words that are wrong, missing or extra. 5% means 1 mistake every 20 words. | lower |
| chrF | How close the instruction is to the reference instruction (0–100). | higher |
| Code names kept | Share of `identifiers` from the reference that appear in the output. | higher |
| Numbers kept | Share of numbers (status codes, sizes...) that appear in the output. | higher |
| Filler words left | "um", "like", "basically"... left in instructions, per 100 instructions. | lower |

Results are written to `runs/stevox/RESULTS.md` and to the Hugging Face model card, with charts made by `charts.py`.

## Watching it while it trains

* **Every hour** a small accuracy check runs on the same held-out clips: transcript errors at normal volume, very quiet
  and whisper, plus instruction quality. The first check runs before any training, so you see the starting point.
* **Every hour** a report email arrives with the step, loss, speed, GPU memory, the accuracy checks and the time left
  (`cloud/report.py`). All logs are also copied to a private Hugging Face repo, so nothing is lost if the server goes.

## Where it runs and what it costs

One **AMD Instinct MI300X** (192 GB GPU memory, 20 CPUs, 240 GB RAM) rented from the AMD Developer Cloud at
**$1.99 per hour**, using PyTorch on **ROCm** (AMD's version of CUDA). The whole run
takes about 10 hours, so about **$20**, with a hard cap of 12 hours (about $24).

The server **deletes itself** when the run ends, whether it succeeded or failed. A separate watchdog on the server
also deletes it at the cap, even if everything else hangs.

Two things specific to AMD GPUs, learned the hard way: the text-to-speech model needs Python 3.12, so it runs in its
own small environment (`requirements-tts.txt`); and its LSTM layers must skip MIOpen (AMD's cuDNN), whose kernels
fail to build for it on this setup.

```bat
:: from the project folder, on Windows
.venv\Scripts\python training\cloud\launch.py create --secrets path\to\.env --hours 12
.venv\Scripts\python training\cloud\launch.py start
.venv\Scripts\python training\cloud\launch.py status
```

`training/cloud/run.sh` is the full pipeline that runs on the server. On any Linux machine with a big GPU you can
run the steps yourself:

```bash
pip install -r training/requirements.txt
python -m training.prepare_speech
python -m training.make_dictation && python -m training.speak_dictation
python -m training.evaluate --out runs/stevox/eval_base.json
python -m training.train --deadline 2026-12-01T06:00:00+00:00
python -m training.evaluate --adapter runs/stevox/best --out runs/stevox/eval_tuned.json
python -m training.publish
```

`python -m training.smoke_local` checks the data and prompt code on any PC in a few seconds, without a big GPU.

## Files

| File | Purpose |
|---|---|
| `augment.py` | Makes clips whispered, quiet, noisy, phone-like or shouted |
| `prepare_speech.py` | Downloads real English speech |
| `make_dictation.py` | Writes coding requests with Gemma 4 31B |
| `speak_dictation.py` | Turns them into audio with Kokoro voices |
| `dataset.py` | Builds model inputs exactly like the app |
| `train.py` | LoRA fine-tuning, stops at a deadline |
| `evaluate.py` | Scores a model at every volume level |
| `publish.py` | Compares, merges, writes the model card, uploads |
| `charts.py` | Before/after charts and the training-progress chart |
| `cloud/launch.py` | Rents the GPU server, starts the run, arms the self-delete |
| `cloud/run.sh` | The full run on the server |
| `cloud/notify.py` | Progress emails and self-delete |
| `cloud/report.py` | The hourly report (progress, loss, accuracy checks) |
| `cloud/check_tts.sh` | 30-second check that the voices work on the server |
| `smoke_local.py` | Fast local check |
