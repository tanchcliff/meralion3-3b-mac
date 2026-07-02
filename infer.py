#!/usr/bin/env python3
"""
Local inference prototype for MERaLiON-3-3B-ASR on macOS.

This script uses the transformers backend with the model's custom code
(trust_remote_code=True).

Usage:
    source venv/bin/activate
    python infer.py audio.wav
    python infer.py a.wav b.wav c.wav --max-new-tokens 512
    python infer.py long_code_switch.wav --chunked
"""

import argparse
import os
import sys
from typing import List, Tuple, Union

import librosa
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = "MERaLiON/MERaLiON-3-3B-ASR"
SAMPLE_RATE = 16000
MAX_CHUNK_SEC = 30.0


def load_model(device: str, dtype: torch.dtype):
    """Load processor and model once, move model to target device/dtype."""
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"Loading {MODEL_ID} on '{device}' with dtype {dtype} ...", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        local_files_only=False,
    ).to(device)
    model.eval()
    print("Model ready.", file=sys.stderr)
    return processor, model, device


def _cast_inputs(inputs: dict, device: str, dtype: torch.dtype):
    """Move tensors to the model device and cast float32 inputs to dtype."""
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            value = value.to(device)
            if value.dtype == torch.float32 and dtype != torch.float32:
                value = value.to(dtype)
            inputs[key] = value
    return inputs


def _build_asr_prompt(processor, query: str = "Please transcribe this speech.") -> str:
    """Render the model's ASR chat prompt."""
    prompt_template = (
        "Instruction: {query} \n"
        "Follow the text instruction based on the following audio: <SpeechHere>"
    )
    conversation = [
        {"role": "user", "content": prompt_template.format(query=query)}
    ]
    return processor.tokenizer.apply_chat_template(
        conversation=conversation, tokenize=False, add_generation_prompt=True
    )


def _split_audio_into_chunks(
    wav: np.ndarray, sr: int = SAMPLE_RATE, max_chunk_sec: float = MAX_CHUNK_SEC
) -> List[Tuple[np.ndarray, float]]:
    """Split mono waveform into non-overlapping chunks (mirrors meralion-3-asr)."""
    wav = np.asarray(wav, dtype=np.float32)
    chunk_samples = max(1, int(max_chunk_sec * sr))
    if wav.shape[0] <= chunk_samples:
        return [(wav, 0.0)]
    return [
        (wav[s : s + chunk_samples], float(s) / sr)
        for s in range(0, wav.shape[0], chunk_samples)
    ]


def transcribe(
    processor: AutoProcessor,
    model: AutoModelForSpeechSeq2Seq,
    device: str,
    dtype: torch.dtype,
    audio_paths: List[str],
    max_new_tokens: int = 256,
) -> List[str]:
    """Transcribe a batch of audio files as one sequence per file."""
    audio_arrays = []
    for path in audio_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        audio, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        audio_arrays.append(audio)

    chat_prompts = [_build_asr_prompt(processor) for _ in audio_paths]
    inputs = processor(text=chat_prompts, audios=audio_arrays)
    inputs = _cast_inputs(inputs, device, dtype)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens)

    # Strip the prompt tokens; keep only the generated part.
    prompt_len = inputs["input_ids"].size(1)
    generated_ids = outputs[:, prompt_len:]
    texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
    return [t.strip() for t in texts]


def transcribe_chunked(
    processor: AutoProcessor,
    model: AutoModelForSpeechSeq2Seq,
    device: str,
    dtype: torch.dtype,
    audio_paths: List[str],
    max_new_tokens: int = 512,
    batch_size: int = 4,
) -> List[str]:
    """
    Transcribe long audio by splitting each file into independent 30 s chunks.

    This mirrors the ``meralion-3-asr`` pip package and is recommended for
    code-switching audio (e.g. English + Cantonese), because each chunk is
    decoded in isolation so the model can switch languages per chunk instead
    of locking onto the dominant language of the whole clip.
    """
    all_chunks: List[np.ndarray] = []
    owners: List[int] = []

    for idx, path in enumerate(audio_paths):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Audio file not found: {path}")
        wav, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        chunks = _split_audio_into_chunks(wav, sr=sr)
        print(
            f"{path}: {len(wav) / SAMPLE_RATE:.2f} s -> {len(chunks)} chunk(s)",
            file=sys.stderr,
        )
        for chunk_wav, offset in chunks:
            all_chunks.append(chunk_wav)
            owners.append(idx)

    chat_prompt = _build_asr_prompt(processor)
    prompts = [chat_prompt] * len(all_chunks)
    outputs: List[str] = []

    for i in range(0, len(all_chunks), batch_size):
        batch_chunks = all_chunks[i : i + batch_size]
        batch_prompts = prompts[i : i + batch_size]
        inputs = processor(text=batch_prompts, audios=batch_chunks)
        inputs = _cast_inputs(inputs, device, dtype)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                no_repeat_ngram_size=6,
            )

        prompt_len = inputs["input_ids"].size(1)
        new_tokens = generated[:, prompt_len:]
        decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(d.strip() for d in decoded)

    # Reassemble per-file transcripts.
    results: List[List[str]] = [[] for _ in audio_paths]
    for owner_idx, text in zip(owners, outputs):
        # Strip occasional speaker tag emitted by the model.
        for tag in ("<Speaker1>:", "<Speaker1>", "Speaker 1:"):
            if text.startswith(tag):
                text = text[len(tag) :].lstrip()
        if text:
            results[owner_idx].append(text)
    return [" ".join(r) for r in results]


def main():
    parser = argparse.ArgumentParser(
        description="Local MERaLiON-3-3B-ASR inference on macOS."
    )
    parser.add_argument(
        "audio",
        nargs="+",
        help="One or more 16 kHz mono WAV/MP3/FLAC files to transcribe.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto",
        help="Device to run inference on. 'auto' prefers MPS on Apple Silicon.",
    )
    parser.add_argument(
        "--dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Model dtype. float16 is faster on MPS; float32 is more stable but slower.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Generation budget. Per chunk when --chunked is set.",
    )
    parser.add_argument(
        "--chunked",
        action="store_true",
        help=(
            "Split each audio into independent 30 s chunks and concatenate "
            "transcripts. Recommended for code-switching / long-form audio "
            "(mirrors the meralion-3-asr pip package)."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of chunks to decode together when --chunked is set.",
    )
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    processor, model, device = load_model(args.device, dtype)

    try:
        if args.chunked:
            results = transcribe_chunked(
                processor,
                model,
                device,
                dtype,
                args.audio,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
            )
        else:
            results = transcribe(
                processor,
                model,
                device,
                dtype,
                args.audio,
                max_new_tokens=args.max_new_tokens,
            )
    except Exception as exc:
        print(f"Transcription failed: {exc}", file=sys.stderr)
        raise

    for path, text in zip(args.audio, results):
        print(f"\n{path}\n{'-' * 40}\n{text}")


if __name__ == "__main__":
    main()
