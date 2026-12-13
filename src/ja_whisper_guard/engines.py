"""Whisper engines: faster-whisper (CTranslate2) and transformers' Whisper (for kotoba-whisper-v2.0).

Any object with ``name: str`` and ``transcribe(x, offset=0.0) -> list[Segment]`` works as an engine.
``x`` is 16 kHz mono float32 (a chunk or the whole file); returned times include ``offset``.

Models are downloaded from the Hugging Face Hub on first use (pass ``local_files_only=True`` to forbid downloads).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .filters import compression_ratio
from .types import Segment, Word


class Engine(Protocol):
    name: str

    def transcribe(self, x: np.ndarray, offset: float = 0.0) -> list[Segment]: ...


def _add_torch_dlls_on_windows() -> None:
    """On Windows, let CTranslate2 find cuBLAS (cublas64_12.dll) in torch's bundled DLLs, if torch is installed.

    The ctranslate2 wheel ships cuDNN but not cuBLAS; ``torch/lib`` has both. Does nothing on other systems.
    """
    if sys.platform != "win32":
        return
    import importlib.util

    spec = importlib.util.find_spec("torch")
    if not spec or not spec.origin:
        return
    lib = Path(spec.origin).parent / "lib"
    if lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")


@dataclass
class DecodeParams:
    beam_size: int = 5
    temperatures: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    # False: a hallucinated or repeated sentence does not pull the next window along with it
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    log_prob_threshold: float = -1.0
    compression_ratio_threshold: float = 2.4
    initial_prompt: str | None = None
    language: str = "ja"
    extra: dict[str, Any] = field(default_factory=dict)  # passed through to WhisperModel.transcribe


class FasterWhisperEngine:
    def __init__(self, model: str = "large-v3", compute_type: str = "int8_float16", device: str = "cuda",
                 params: DecodeParams | None = None, local_files_only: bool = False, **model_kw: Any):
        _add_torch_dlls_on_windows()
        from faster_whisper import WhisperModel

        self.name = f"faster-whisper-{Path(model).name}:{compute_type}"
        self.params = params or DecodeParams()
        self.model = WhisperModel(model, device=device, compute_type=compute_type, local_files_only=local_files_only,
                                  **model_kw)

    def transcribe(self, x: np.ndarray, offset: float = 0.0) -> list[Segment]:
        p = self.params
        segs, _info = self.model.transcribe(
            x, language=p.language, task="transcribe", beam_size=p.beam_size, temperature=list(p.temperatures),
            condition_on_previous_text=p.condition_on_previous_text, word_timestamps=True, vad_filter=False,
            no_speech_threshold=p.no_speech_threshold, log_prob_threshold=p.log_prob_threshold,
            compression_ratio_threshold=p.compression_ratio_threshold, initial_prompt=p.initial_prompt,
            **p.extra,
        )
        out = []
        for s in segs:
            words = [Word(round(w.start + offset, 3), round(w.end + offset, 3), w.word, float(w.probability))
                     for w in (s.words or [])]
            out.append(Segment(round(s.start + offset, 3), round(s.end + offset, 3), s.text, words,
                               float(s.avg_logprob), float(s.no_speech_prob), float(s.compression_ratio),
                               float(s.temperature)))
        return out


class HFWhisperEngine:
    """transformers' Whisper, written for kotoba-whisper-v2.0 (needs the ``[transformers]`` extra).

    Fixes needed for that model (details in docs/evaluation.md):

    - ``generation_config.alignment_heads`` is inherited from large-v3 (layers 7-31) while the distilled decoder has
      2 layers. Using all heads of both layers for the cross-attention DTW keeps word times aligned; the last layer
      alone put words 10+ s off in the second half of a 30 s window.
    - The encoder runs first and its output is passed to ``generate``; letting ``generate`` run it kept the encoder
      attentions for DTW (reserved VRAM 4.5 GB vs 1.7 GB).
    - With ``encoder_outputs`` passed in, ``generate``'s internal seek decodes the same encoder output again and
      repeats sentences, so only the first decode is used and seeking is done here (like faster-whisper: the next
      window starts at the last closed timestamp).
    - Token log-probabilities come from teacher-forcing the decoded sequence (cheap with 2 decoder layers);
      no_speech_prob is the ``<|nospeech|>`` probability after ``<|startoftranscript|>``. Greedy decoding only.
    """

    def __init__(self, model: str = "kotoba-tech/kotoba-whisper-v2.0", dtype: str = "float16", device: str = "cuda",
                 params: DecodeParams | None = None, align_layers: Sequence[int] | None = None,
                 local_files_only: bool = False):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.name = f"{model.split('/')[-1]}:{dtype}"
        self.params = params or DecodeParams(beam_size=1)
        self.device = device
        self.dtype = getattr(torch, dtype)
        self.proc = WhisperProcessor.from_pretrained(model, local_files_only=local_files_only)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype,
                                                                     local_files_only=local_files_only)
        self.model.to(device).eval()
        cfg = self.model.config
        layers = list(align_layers) if align_layers is not None else list(range(cfg.decoder_layers))
        self.model.generation_config.alignment_heads = [[int(lay), h] for lay in layers
                                                        for h in range(cfg.decoder_attention_heads)]
        tok = self.proc.tokenizer
        self.tok = tok
        self.ts_begin = tok.convert_tokens_to_ids("<|0.00|>")
        self.eot = tok.eos_token_id
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        self.no_speech_id = tok.convert_tokens_to_ids("<|nospeech|>")
        self.lang_id = tok.convert_tokens_to_ids(f"<|{self.params.language}|>")
        self.task_id = tok.convert_tokens_to_ids("<|transcribe|>")
        self.special_ids = set(tok.all_special_ids)

    def _window(self, x: np.ndarray, offset: float) -> tuple[list[Segment], float | None]:
        """Decode one window of up to 30 s."""
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        f = self.proc.feature_extractor(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        feats = f.input_features.to(self.device, self.dtype)
        p = self.params
        with torch.no_grad():
            enc = self.model.model.encoder(feats).last_hidden_state
            dec = self.model.model.decoder(input_ids=torch.tensor([[self.sot]], device=self.device),
                                           encoder_hidden_states=enc).last_hidden_state
            logits = self.model.proj_out(dec)[0, -1].float()
            no_speech = float(torch.softmax(logits, -1)[self.no_speech_id]) if self.no_speech_id is not None else 0.0
            gen = self.model.generate(
                input_features=feats, encoder_outputs=BaseModelOutput(last_hidden_state=enc),
                attention_mask=f.attention_mask.to(self.device), language=p.language, task="transcribe",
                return_timestamps=True, return_token_timestamps=True, return_dict_in_generate=True,
                num_beams=p.beam_size, do_sample=False,
            )
            segs0 = gen["segments"][0]
            if not segs0:
                return [], None
            res = segs0[0]["result"]  # first decode only (see the class docstring)
            seq_all = res["sequences"].tolist()
            tts_all = res["token_timestamps"].tolist()
            k = 0
            while k < len(seq_all) and seq_all[k] in self.special_ids and seq_all[k] < self.ts_begin:
                k += 1  # forced tokens (SOT, language, task)
            seq, tts = seq_all[k:], tts_all[k:]
            logps = [0.0] * len(seq)
            if seq:
                prompt = [self.sot, self.lang_id, self.task_id]
                ids = torch.tensor([prompt + seq[:-1]], device=self.device)
                h = self.model.model.decoder(input_ids=ids, encoder_hidden_states=enc).last_hidden_state
                rows = torch.log_softmax(self.model.proj_out(h)[0].float(), -1)[len(prompt) - 1:]
                logps = rows.gather(1, torch.tensor(seq, device=self.device)[:, None])[:, 0].tolist()
        return self._parse(seq, tts, logps, offset, no_speech, len(x) / 16000)

    def _parse(self, seq, tts, logps, offset, no_speech, win_dur) -> tuple[list[Segment], float | None]:
        segs: list[Segment] = []
        cur_ids: list[int] = []
        cur_idx: list[int] = []
        seg_start: float | None = None
        last_complete_end: float | None = None

        def flush(end_t: float) -> None:
            nonlocal cur_ids, cur_idx, seg_start
            if cur_ids:
                words = self._words(seq, cur_idx, tts, logps, offset, end_t)
                text = self.tok.decode(cur_ids)
                lp = [logps[i] for i in cur_idx]
                segs.append(Segment(round(offset + (seg_start or 0.0), 3), round(offset + end_t, 3), text, words,
                                    float(np.mean(lp)) if lp else 0.0, no_speech, compression_ratio(text)))
            cur_ids, cur_idx, seg_start = [], [], None

        for i, t in enumerate(seq):
            if t == self.eot:
                break
            if t >= self.ts_begin:
                ts = (t - self.ts_begin) * 0.02
                if seg_start is None and not cur_ids:
                    seg_start = ts
                else:
                    flush(ts)
                    last_complete_end = ts
                continue
            if t in self.special_ids:
                continue
            cur_ids.append(t)
            cur_idx.append(i)
        if cur_ids:  # a segment cut off by the end of the window has no closing timestamp
            flush(min(win_dur, max(tts[cur_idx[-1]] if cur_idx else 0.0, (seg_start or 0.0) + 0.5)))
        return segs, last_complete_end

    def _words(self, seq, idx, tts, logps, offset, seg_end) -> list[Word]:
        """Join tokens until they decode to complete UTF-8. ``token_timestamps[i]`` is the END of token i (measured
        against faster-whisper word times); the start is the previous token's value."""
        words: list[Word] = []
        buf: list[int] = []
        bstart = 0.0
        bprob: list[float] = []
        for i in idx:
            if not buf:
                bstart = tts[i - 1] if i >= 1 else tts[i]
            buf.append(seq[i])
            bprob.append(float(np.exp(logps[i])))
            text = self.tok.decode(buf)
            if "�" in text:
                continue
            end = tts[i] if i < len(tts) else seg_end
            if end - bstart > 1.2:  # the first word of a segment stretches back to the segment start; trim it
                bstart = end - 0.4
            words.append(Word(round(offset + bstart, 3), round(offset + max(end, bstart), 3), text,
                              float(np.mean(bprob))))
            buf, bprob = [], []
        return words

    def transcribe(self, x: np.ndarray, offset: float = 0.0) -> list[Segment]:
        win = 30.0
        n = len(x)
        pos = 0.0
        out: list[Segment] = []
        while pos < n / 16000 - 0.1:
            a, b = int(pos * 16000), int(min(n, (pos + win) * 16000))
            segs, last_end = self._window(x[a:b], offset + pos)
            full = (b - a) / 16000 >= win - 0.01
            if full and last_end is not None and last_end > 1.0 and segs:
                # drop the segment cut off at the window end and continue from the last closed timestamp
                out += [s for s in segs if s.end <= offset + pos + last_end + 1e-6]
                pos += last_end
            else:
                out += segs
                pos += win
        return out


def _ct2(compute_type: str):
    def make(model: str | None = None, **kw: Any) -> FasterWhisperEngine:
        if not model:
            raise ValueError("kotoba-v2-ct2-* needs model=<path to the converted CTranslate2 model> "
                             "(see 'kotoba-whisper as CTranslate2' in the README)")
        return FasterWhisperEngine(model, compute_type, **kw)

    return make


ENGINES = {
    "fw-large-v3-int8": lambda model=None, **kw: FasterWhisperEngine(model or "large-v3", "int8_float16", **kw),
    "fw-large-v3-fp16": lambda model=None, **kw: FasterWhisperEngine(model or "large-v3", "float16", **kw),
    "kotoba-v2-hf-fp16": lambda model=None, **kw: HFWhisperEngine(model or "kotoba-tech/kotoba-whisper-v2.0",
                                                                  "float16", **kw),
    "kotoba-v2-ct2-fp16": _ct2("float16"),
    "kotoba-v2-ct2-int8": _ct2("int8_float16"),
}


def make_engine(name: str, model: str | None = None, **kw: Any) -> Engine:
    """Create an engine by name (``ENGINES``). ``model`` overrides the model id or local path."""
    if name not in ENGINES:
        raise ValueError(f"unknown engine: {name} (known: {', '.join(ENGINES)})")
    return ENGINES[name](model=model, **kw)
