"""Word-level timestamp grouping, SenseVoice metadata extraction, and Parakeet-TDT helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class WordTimestamp:
    """Single recognized word aligned to the utterance timeline (seconds)."""

    word: str
    start_s: float
    end_s: float
    duration_s: float

    def to_dict(self) -> dict[str, float | str]:
        return {
            "word": self.word,
            "start_s": round(self.start_s, 4),
            "end_s": round(self.end_s, 4),
            "duration_s": round(self.duration_s, 4),
        }


def group_token_timestamps(
    tokens: Sequence[str],
    timestamps: Sequence[float],
    durations: Sequence[float] | None = None,
) -> list[WordTimestamp]:
    """Merge SentencePiece/BPE subword tokens into word spans with start/end/duration."""
    if not tokens or not timestamps:
        return []
    count = min(len(tokens), len(timestamps))
    has_durs = durations is not None and len(durations) >= count
    words: list[WordTimestamp] = []
    cur_text = ""
    cur_start = 0.0
    cur_end = 0.0

    def _flush() -> None:
        nonlocal cur_text
        cleaned = cur_text.strip()
        if cleaned:
            end_s = max(cur_start, cur_end)
            words.append(
                WordTimestamp(
                    word=cleaned,
                    start_s=cur_start,
                    end_s=end_s,
                    duration_s=max(0.0, end_s - cur_start),
                )
            )
        cur_text = ""

    for i in range(count):
        raw_tok = str(tokens[i])
        ts = float(timestamps[i])
        if not raw_tok:
            continue
        if has_durs and durations is not None:
            tok_end = ts + max(0.0, float(durations[i]))
        elif i + 1 < count:
            tok_end = max(ts, float(timestamps[i + 1]))
        else:
            tok_end = ts + 0.06

        starts_word = raw_tok.startswith((" ", "\u2581"))
        piece = raw_tok.replace("\u2581", " ").strip()
        if not piece:
            continue
        # Standalone punctuation attaches to current word if one is open.
        if not starts_word and not cur_text:
            cur_text = piece
            cur_start = ts
            cur_end = tok_end
        elif starts_word:
            _flush()
            cur_text = piece
            cur_start = ts
            cur_end = tok_end
        else:
            cur_text += piece
            cur_end = max(cur_end, tok_end)

    _flush()
    return words


def extract_result_metadata(result: Any) -> dict[str, Any]:
    """Extract `tokens`, `timestamps`, `durations`, `event`, `emotion`, and `lang` safely."""
    raw_tokens = getattr(result, "tokens", None) or []
    raw_ts = getattr(result, "timestamps", None) or []
    raw_durs = getattr(result, "durations", None) or []
    tokens = [str(t) for t in raw_tokens]
    timestamps = [float(t) for t in raw_ts]
    durations = [float(d) for d in raw_durs]
    event = str(getattr(result, "event", "") or "")
    emotion = str(getattr(result, "emotion", "") or "")
    lang = str(getattr(result, "lang", "") or "")
    words = group_token_timestamps(tokens, timestamps, durations or None)
    return {
        "tokens": tokens,
        "timestamps": timestamps,
        "durations": durations,
        "words": words,
        "event": event,
        "emotion": emotion,
        "lang": lang,
    }


def resolve_parakeet_files(model_dir: Path) -> dict[str, Path]:
    """Locate encoder, decoder, joiner, and tokens files in a Parakeet-TDT directory."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Parakeet model directory not found: {model_dir}")

    def _pick(*names: str) -> Path:
        for name in names:
            cand = model_dir / name
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
        raise FileNotFoundError(f"Missing any of {names} in {model_dir}")

    return {
        "encoder": _pick("encoder.int8.onnx", "encoder.onnx"),
        "decoder": _pick("decoder.int8.onnx", "decoder.onnx"),
        "joiner": _pick("joiner.int8.onnx", "joiner.onnx"),
        "tokens": _pick("tokens.txt"),
    }


def is_parakeet_dir_ready(model_dir: Path) -> bool:
    try:
        resolve_parakeet_files(model_dir)
        return True
    except FileNotFoundError:
        return False


def build_parakeet_recognizer(sherpa_onnx_mod: Any, model_dir: Path, *, num_threads: int = 4) -> Any:
    """Create a `sherpa_onnx.OfflineRecognizer` for a NeMo Parakeet-TDT transducer model."""
    files = resolve_parakeet_files(model_dir)
    return sherpa_onnx_mod.OfflineRecognizer.from_transducer(
        encoder=str(files["encoder"]),
        decoder=str(files["decoder"]),
        joiner=str(files["joiner"]),
        tokens=str(files["tokens"]),
        num_threads=max(1, int(num_threads)),
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        model_type="nemo_transducer",
        debug=False,
        provider="cpu",
    )


def decode_with_metadata(
    recognizer: Any,
    samples: np.ndarray,
    sample_rate: int,
) -> tuple[str, dict[str, Any]]:
    """Decode float32 mono waveform and return `(raw_text, metadata_dict)`."""
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    res = stream.result
    raw_text = str(getattr(res, "text", "") or "")
    return raw_text, extract_result_metadata(res)
