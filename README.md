<div align="center">

<img src="assets/logo.png" width="72" alt="stevox logo">

# stevox

**Talk to your coding agent. stevox sends it a clear instruction.**

Hold a hotkey, ramble naturally, release. A short, direct instruction lands in your editor, terminal or AI chat.
It runs 100% locally on an 8 GB laptop GPU.

`Gemma 4 E2B (audio in)` · `custom CUDA kernels` · `int4` · `CUDA graphs` · `ASD-STE100` · `PySide6` · `Windows`

</div>

---

<table>
<tr>
<td width="50%"><b>You say (14 s, 39 words)</b><br><br>
<i>"So I was thinking the parse config function is kind of failing, I think, when you pass the verbose flag. Can you take a look at that and figure out why… actually no wait, it's the quiet flag, not verbose."</i></td>
<td width="50%"><b>Your agent gets (8 words, 0.33 s later)</b><br><br>
<code>Fix the `parseConfig` function. Check the `quiet` flag.</code></td>
</tr>
</table>

<p align="center"><img src="docs/images/home.png" width="88%" alt="stevox main window"></p>

## Why I built this

Talking to an AI coding agent is faster than typing, but voice dictation tools write down **exactly** what you said. Natural speech is full of filler ("um", "so basically", "kind of"),
hedging, buzzwords, false starts and self-corrections ("verbose… no wait, quiet").

A literal transcript sent to a coding agent has two costs:

1. **It wastes tokens.** On my test clips, about half the spoken words carried no instruction.
2. **It makes the instruction less clear.** The agent must guess which part is the real request, and whether
   "verbose" or "quiet" is the flag you meant. Vague input gives wrong code.

Aircraft maintenance solved this problem decades ago with
[ASD-STE100 Simplified Technical English](https://www.asd-ste100.org/): imperative sentences, one instruction per
sentence, a small approved vocabulary, no ambiguity. stevox applies those rules to what you say to your coding agent.
It is a dictation tool that writes what you *meant*, in the form an agent understands best.

I had two more constraints:

* **Fully local and private.** Your voice and code names never leave your machine.
* **Fast on the laptop I actually have.** That is an RTX 4060 Laptop with 8 GB VRAM, and often only ~3.5 GB of it is free.
  Getting that right needed custom CUDA kernels.

## What it does

* **One model, audio in directly.** Gemma 4 E2B hears the audio and writes the instruction in one pass. There is no
  separate speech-to-text model, so the model can use tone and self-corrections.
* **ASD-STE100 style.** Output is imperative, one instruction per sentence, in short common words. Code names, file
  paths, flags and numbers stay exactly as spoken. An optional STE dictionary steers the model toward approved verbs.
* **Desktop app like a dictation tool.**
  * Hold <kbd>Ctrl</kbd>+<kbd>Win</kbd> to talk and release to paste. <kbd>Space</kbd> switches to hands-free and <kbd>Esc</kbd> cancels.
  * A floating pill never takes focus from your editor.
  * Auto-paste restores your clipboard afterwards.
  * The app also has a tray icon, history with search, a custom vocabulary and a hotkey recorder.
* **Long dictation.** Speech is split at pauses into chunks of 28 s or less. Each chunk sees the earlier output, so
  nothing is repeated.
* **Quiet or noisy mics.** Level normalization and a dead-mic check handle both.

<p align="center"><img src="docs/images/pill.png" width="420" alt="pill states: loading, listening, hands-free, thinking, done, copied, idle"></p>

### Screenshots

<table>
<tr>
<td align="center"><img src="docs/images/history.png" alt="History"><br><sub>History with search</sub></td>
<td align="center"><img src="docs/images/style.png" alt="Writing style"><br><sub>Writing style (ASD-STE100)</sub></td>
<td align="center"><img src="docs/images/settings.png" alt="Settings"><br><sub>Settings and hotkey recorder</sub></td>
</tr>
</table>

## Performance

Measured on an RTX 4060 Laptop with 5 rambling coding requests of ~14 s each (`eval/run_eval.py`):

| | HF transformers (int4 + `generate`) | **stevox** |
|---|---|---|
| Decode speed | 26 tok/s | **132 tok/s** (5×) |
| Time to first token (audio encode + ~950-token prefill) | 125 ms | 125 ms |
| End-to-end: 14 s of speech → instruction | 1.18 s | **0.33 s** |
| Peak VRAM | — | **2.2 GB** |
| Output length vs. spoken words | — | **~50% fewer tokens** |

Intent was kept in 4 of 5 eval clips. The eval clips are text-to-speech and few, so treat this as a sanity check,
not a benchmark. A larger English eval set at every volume, from whisper to loud, is on the roadmap.

## How it fits in 8 GB

| Part | Where | Size |
|---|---|---|
| Decoder linears (q/k/v/o, MLP, per-layer gates) | GPU, int4 group-64 (custom kernels) | ~0.9 GB |
| Tied LM head (262k vocab) | GPU, int4 | ~0.2 GB |
| Audio encoder + projector | GPU, bf16 | ~0.6 GB |
| Per-layer embeddings (4.7 GB) + input embeddings (0.8 GB) | **disk, memory-mapped**: one row read per token | ~0 |
| Vision tower | not loaded | 0 |

### Custom CUDA kernels ([`stevox/runtime/csrc/w4a16.cu`](stevox/runtime/csrc/w4a16.cu))

| Kernel | What it does | Gain |
|---|---|---|
| `gemv_w4` | int4×bf16 GEMV for decode: 128-bit loads, fp32 accumulation, zero-point folded algebraically (`s·Σqx + z·Σx`) | 3.5–3.7× vs bf16 cuBLAS |
| `gemv_w4_geglu` | gate + up projections + `gelu_tanh(g)·u` in one pass | 2.1× vs separate |
| `qkv_post` | q/k/v RMSNorm + RoPE (cos/sin in-kernel from the position on the GPU) + KV-cache write | 1 launch instead of ~14 |
| `decode_attn_split` | flash-decoding (split-K) for 8 query heads sharing 1 KV head, sliding window + full attention | 2.2× vs one block per head |
| `dequant_w4` + cuBLAS, `rmsnorm` | prefill path; fused bit-exact RMSNorm | — |

### CUDA-graph decoder ([`stevox/runtime/fastdecode.py`](stevox/runtime/fastdecode.py))

1. HF runs the prefill, which includes the audio.
2. The KV cache is copied into static buffers.
3. The whole decode step is captured **once as a CUDA graph**: all 35 layers, the int4 LM head and argmax.
4. The graph is replayed for each token. The position lives on the GPU, so the graph stays valid as the sequence grows.

Greedy output matches HF `generate` token for token on 4 of 5 clips. The fifth differs on a near-tie in its last
words, caused by bf16 rounding.

## Quick start (Windows)

**Requirements**
* An NVIDIA GPU with ≥ 4 GB free VRAM
* CUDA Toolkit 12.6
* VS 2022 Build Tools (C++)
* Python 3.12+ from python.org

```bat
git clone https://github.com/shreesha345/stevox.git
cd stevox
setup.bat
```

`setup.bat` creates `.venv`, installs PyTorch (CUDA) and the requirements, downloads Gemma 4 E2B (~10 GB), builds
`stevox.exe` and adds Start Menu and Desktop shortcuts. Before the model download, accept the Gemma license on
Hugging Face and run `hf auth login`.

On the first start, stevox quantizes the model to int4 and compiles the kernels. This happens once and takes a few
minutes. After that, startup takes ~13 s.

| | |
|---|---|
| **Start** | `stevox.exe`, or the Start Menu or Desktop icon |
| **Talk** | Hold <kbd>Ctrl</kbd>+<kbd>Win</kbd>, speak, release |
| **Stop** | **Quit stevox** (window or tray), the **Stop stevox** shortcut, `stop-stevox.bat` or `stevox.exe --stop` |
| **Files** | `python -m stevox clip.wav --transcript` |

Add your project's names (libraries, functions, services) on the **Vocabulary** page, so the model spells them
exactly.

## Model

stevox runs [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) and quantizes it locally to int4.
A model fine-tuned on English speech, from whispered to loud, for both verbatim transcripts and STE instructions is
in training. See [training/](training/) for how it is trained, in plain words. It will be published on Hugging Face
and linked here.

## Project structure

```
stevox/
├── stevox/
│   ├── runtime/           # GPU runtime: model loading, int4 quantization, CUDA kernels, CUDA-graph decoder
│   │   ├── csrc/w4a16.cu  #   custom CUDA kernels (pybind11 / torch extension)
│   │   ├── engine.py      #   loads Gemma 4 E2B into ~2 GB: int4 weights, mmap embeddings, audio tower
│   │   ├── fastdecode.py  #   CUDA-graph decode loop
│   │   ├── quant.py       #   W4 group-64 quantization + W4Linear
│   │   └── kernels.py     #   builds/loads the extension (cached per GPU arch + source hash)
│   ├── pipeline.py        # audio → chunks at pauses → model → instruction (+ transcript)
│   ├── ste.py             # ASD-STE100 rules, filler/buzzword filter, dictionary support
│   ├── desktop/           # PySide6 app: tray, pill overlay, hotkey, recorder, main window, paste
│   └── __main__.py        # CLI for audio files
├── tests/                 # kernels, decoder vs HF, STE filter, hotkey state machine, robustness, launcher
├── eval/                  # eval clips + intent / token-savings / latency eval
├── training/              # fine-tuning: data, whisper-to-loud augmentation, LoRA training, evals (plain-words README)
├── tools/                 # native launcher (C), shortcut installer, STE dictionary importer
├── docs/images/           # screenshots
├── assets/                # icon
├── setup.bat              # one-time setup
├── stop-stevox.bat
└── stevox-app.pyw         # app entry point (stevox.exe starts this)
```

## Tests

```bat
.venv\Scripts\python tests\test_kernels.py      &rem kernels vs PyTorch reference + microbenchmarks
.venv\Scripts\python tests\test_fastdecode.py   &rem CUDA-graph decoder vs HF generate
.venv\Scripts\python tests\test_robustness.py   &rem 42 s dictation, quiet/noisy mic, worker thread
.venv\Scripts\python tests\test_ste.py          &rem STE filter keeps meaning and code tokens
.venv\Scripts\python tests\test_hotkey.py       &rem hold / hands-free / cancel state machine
.venv\Scripts\python tests\test_launcher.py     &rem stevox.exe start, single instance, --stop
.venv\Scripts\python eval\run_eval.py           &rem intent, token savings, latency
```

## The ASD-STE100 dictionary (optional)

ASD-STE100 is copyrighted by ASD and may not be redistributed, so it is **not bundled**. Without it, stevox still
applies the STE writing rules in the prompt and a project-written filler and buzzword filter.

To add a vocabulary, build a local `ste_dictionary.csv`. Git ignores this file.

```bat
.venv\Scripts\pip install biz-dfch-ste100vocab   &rem unofficial, AGPL-3.0, not affiliated with ASD
.venv\Scripts\python tools\import_ste_vocab.py
```

STE was written for aircraft maintenance and rejects everyday software verbs: a blind swap would turn "run the tests"
into "operate the tests". The importer therefore marks about 150 software terms (run, build, return, call…) as
approved technical verbs, and replaces words only when the replacement is safe.

## Roadmap

- [ ] Fine-tune on English speech at every volume, from whisper to loud (verbatim transcript + STE instruction), and publish the weights
- [ ] Show the clean transcript next to the instruction in the app
- [ ] Larger eval set with real voices
- [ ] macOS / Linux support

## Acknowledgements

[Gemma 4](https://ai.google.dev/gemma) by Google DeepMind · [ASD-STE100](https://www.asd-ste100.org/) ·
Hugging Face Transformers · PySide6

## License

[MIT](LICENSE) for the stevox code. The Gemma 4 model weights are covered by Google's
[Gemma license](https://ai.google.dev/gemma/terms), and ASD-STE100 is © ASD. Neither is included in this repository.
