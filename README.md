# MERaLiON-3-3B-ASR Local Inference on macOS

A working local-inference prototype for
[`MERaLiON/MERaLiON-3-3B-ASR`](https://huggingface.co/MERaLiON/MERaLiON-3-3B-ASR)
on Apple Silicon (and CPU) Macs.

## Requirements

- macOS with Apple Silicon (MPS) or Intel CPU
- Python 3.10–3.12 recommended (tested on 3.12)
- ~8 GB free disk space for the model weights
- 16 GB+ RAM recommended; 32 GB is more than sufficient

## Setup

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Important:** `transformers` is pinned to `4.50.1` because the model's
> custom code imports `HybridCache` from `transformers.cache_utils`, which
> moved in newer transformers versions.

## Quick start

```bash
source venv/bin/activate
python infer.py audio.wav
```

Batch inference:

```bash
python infer.py a.wav b.wav c.wav --max-new-tokens 512
```

Code-switching / long-form audio (e.g. English + Cantonese):

```bash
python infer.py audio.wav --chunked --max-new-tokens 512
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--device` | `auto` | `auto`, `mps`, or `cpu` |
| `--dtype` | `float16` | `float16` (faster) or `float32` (more stable) |
| `--max-new-tokens` | `256` | Generation budget per 30 s audio chunk |
| `--chunked` | off | Split audio into independent 30 s chunks and concatenate transcripts |
| `--batch-size` | `4` | Number of chunks to decode together when `--chunked` is set |

## Why `--chunked` matters for code-switching

By default, `infer.py` feeds the whole audio clip to the model as **one long
sequence**: the processor expands `<SpeechHere>` into
`300 speech tokens × number_of_30s_chunks` and the model runs a single
`generate()` call. On code-switching audio this often makes the decoder lock
onto the dominant language (usually English) and translate or drop the
non-English portions.

With `--chunked`, each 30 s window is transcribed independently and the
results are concatenated. This matches the behaviour of the
[`meralion-3-asr`](https://pypi.org/project/meralion-3-asr/) pip package and
lets the model switch languages per chunk, which is why it recovers
Cantonese/Hokkien/etc. segments that the default mode misses.

### Example on the sample audio

Default (single-sequence) output — the Cantonese movie anecdote is rendered in
English:

```text
... I want to use perhaps a cantonese movie anecdote and i will translate it
it goes like this gong. Now, I want to reassure ...
```

With `--chunked --max-new-tokens 512` — the same Cantonese segment is
preserved as Cantonese characters:

```text
... I want to use perhaps a Cantonese movie anecdote, and i'll translate it
goes like this, gong. 讲你又唔听听你又唔明明你又唔做做你要做错错你又唔认
认你又唔改改你又唔服咁你叫我点啊 ...
```

## Notes

- Input audio is resampled to **mono 16 kHz** automatically.
- The model expects a chat-formatted prompt with a `<SpeechHere>` placeholder;
  `infer.py` builds that prompt for you.
- First run downloads ~6 GB of weights from Hugging Face.
- The open-weights 3 B model supports Cantonese, but the hosted
  **MERaLiON-3-ASR-API** is explicitly tuned for stronger Cantonese/Hokkien
  recognition. If you need production-grade dialect handling, consider the API
  or the `meralion-3-asr` package.
