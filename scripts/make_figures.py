"""Build the README figures in docs/images/ (synthetic signals and measured numbers from docs/evaluation.md).

    pip install matplotlib && pip install -e ".[ja]"
    JWG_FIGURE_FONT_DIR=/path/to/noto-cjk python scripts/make_figures.py

Japanese text uses Noto Sans CJK JP (SIL OFL; installed system-wide, or the folder in JWG_FIGURE_FONT_DIR).

No recordings, models or private data are used. The hero and VAD figures use synthetic signals; the hero's
"after" row is produced by running this library's filters on the illustrated Whisper output.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from ja_whisper_guard import Segment, Word, postprocess  # noqa: E402
from ja_whisper_guard.vad import FRAME, windowed_probs  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
ACCENT = "#257de0"
GRAY = "#9a9a9a"
LIGHT = "#d4d4d4"
INK = "#191919"
INK2 = "#666666"
DPI = 100


def _font() -> None:
    """A sans-serif font with Japanese glyphs (Noto Sans CJK JP / Noto Sans JP), DejaVu Sans for the rest."""
    extra_dir = os.environ.get("JWG_FIGURE_FONT_DIR")  # e.g. a folder with NotoSansCJKjp-Regular.otf
    if extra_dir:
        for f in sorted(Path(extra_dir).glob("*.[ot]tf")):
            font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    jp = next((n for n in ("Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "Yu Gothic") if n in names), None)
    if jp is None:
        raise SystemExit("install a Japanese sans-serif font (Noto Sans CJK JP)")
    plt.rcParams.update({
        "font.family": ["DejaVu Sans", jp], "font.size": 13, "axes.edgecolor": LIGHT, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def _syllables(rng, t0, t1, sr, f0=210.0):
    """Speech-like: harmonics of a gliding f0 with a syllable-rate envelope."""
    n = int((t1 - t0) * sr)
    t = np.arange(n) / sr
    f = f0 * (1 + 0.08 * np.sin(2 * np.pi * 0.7 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 8))
    env = np.clip(np.sin(2 * np.pi * 4.2 * t + rng.uniform(0, 6)) * 0.6 + 0.5, 0, 1) ** 1.5
    env *= np.minimum(1, np.minimum(t, t[-1] - t) / 0.08)
    return 0.32 * x * env


def _nonspeech(rng, t0, t1, sr):
    """Breaths and a voiced sigh: band noise bursts plus a low hum with slow swells."""
    n = int((t1 - t0) * sr)
    t = np.arange(n) / sr
    burst = (np.sin(2 * np.pi * 0.45 * t) * 0.5 + 0.5) ** 3
    noise = np.convolve(rng.standard_normal(n), np.ones(6) / 6, mode="same")
    hum = np.sin(2 * np.pi * np.cumsum(260 + 40 * np.sin(2 * np.pi * 0.3 * t)) / sr)
    return 0.22 * noise * burst + 0.1 * hum * burst


def hero() -> None:
    sr = 4000
    rng = np.random.default_rng(3)
    dur = 30.0
    x = 0.004 * rng.standard_normal(int(dur * sr))
    speech = [(1.0, 3.6, "たくみくん、もう寝ちゃった？"), (9.6, 12.0, "ううん、まだ起きてるよ。"),
              (21.0, 24.4, "明日は休みだから、ゆっくりしよう。")]
    for a, b, _ in speech:
        x[int(a * sr): int(a * sr) + int((b - a) * sr)] += _syllables(rng, a, b, sr)
    nv = (4.4, 9.0)
    x[int(nv[0] * sr): int(nv[0] * sr) + int((nv[1] - nv[0]) * sr)] += _nonspeech(rng, *nv, sr)

    def seg(text, a, b, **kw):
        step = (b - a) / len(text)
        ws = [Word(round(a + i * step, 3), round(a + (i + 1) * step, 3), c, kw.get("prob", 0.93))
              for i, c in enumerate(text)]
        return Segment(a, b, text, ws, kw.get("lp", -0.25), kw.get("ns", 0.05), kw.get("cr", 1.2))

    raw = [
        seg(speech[0][2], 1.0, 3.6),
        seg("ええええええええええええ", 4.6, 7.2, lp=-0.9, ns=0.3),
        seg("はぁ", 7.6, 8.6, prob=0.6),
        seg(speech[1][2], 9.6, 12.0),
        seg("ご視聴ありがとうございました", 14.5, 17.5, lp=-0.4, ns=0.5),
        seg("アーメン", 18.2, 19.2, lp=-1.4, ns=0.85),
        seg(speech[2][2], 21.0, 24.4),
        seg("チャンネル登録お願いします", 26.0, 28.8, lp=-0.5, ns=0.6),
    ]
    res = postprocess(raw)
    reasons = {round(d.start, 1): d.reason for d in res.dropped}

    fig = plt.figure(figsize=(12, 6.6), dpi=DPI)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 2.1], hspace=0.16, left=0.03, right=0.985, top=0.9, bottom=0.08)
    ax0 = fig.add_subplot(gs[0])
    t = np.arange(len(x)) / sr
    ax0.plot(t, x, color=GRAY, lw=0.5)
    ax0.axvspan(*nv, color=LIGHT, alpha=0.5, lw=0)
    ax0.text(6.7, -0.72, "breath / sigh", ha="center", color=INK2, fontsize=11.5)
    ax0.text(17.5, -0.72, "room noise only", ha="center", color=INK2, fontsize=11.5)
    for k, s in enumerate(raw, 1):
        kept = round(s.start, 1) not in reasons
        c = ACCENT if kept else GRAY
        ax0.plot([s.start, s.end], [0.62, 0.62], color=c, lw=3, solid_capstyle="butt")
        ax0.text((s.start + s.end) / 2, 0.7, str(k), ha="center", va="bottom", fontsize=12, color=c, weight="bold")
    ax0.set_ylim(-0.85, 0.95)
    ax0.set_xlim(0, dur)
    ax0.set_yticks([])
    ax0.spines["left"].set_visible(False)
    ax0.set_xticks(range(0, 31, 5), [f"{v} s" for v in range(0, 31, 5)])
    ax0.tick_params(labelsize=11)

    ax1 = fig.add_subplot(gs[1])
    ax1.axis("off")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(len(raw) + 0.6, -1.0)
    cols = (0.0, 0.035, 0.40, 0.58)
    for xpos, head in zip(cols, ("#", "Whisper output (word_timestamps=True)", "", "after ja_whisper_guard.postprocess")):
        ax1.text(xpos, -0.6, head, fontsize=12, color=INK2, va="center")
    ax1.plot([0, 1], [-0.15, -0.15], color=LIGHT, lw=1)
    kept_lines = {round(ln.start, 1): ln for ln in res.lines}
    for k, s in enumerate(raw, 1):
        y = k - 0.4
        key = round(s.start, 1)
        dropped = key in reasons
        c = GRAY if dropped else INK
        ax1.text(cols[0], y, str(k), fontsize=12, color=GRAY if dropped else ACCENT, va="center", weight="bold")
        ax1.text(cols[1], y, s.text, fontsize=12.5, color=c, va="center")
        if dropped:
            ax1.text(cols[2], y, "dropped: " + reasons[key], fontsize=12, color=INK2, va="center", style="italic")
        else:
            ln = next((v for kk, v in kept_lines.items() if abs(kk - key) < 0.6), None)
            if ln is not None:
                ax1.text(cols[2], y, "kept", fontsize=12, color=ACCENT, va="center")
                ax1.text(cols[3], y, " / ".join(w.text for w in ln.words), fontsize=12.5, color=INK, va="center")
                ax1.text(0.995, y, f"{ln.start:.2f}-{ln.end:.2f} s", fontsize=11, color=INK2, va="center", ha="right")
    fig.suptitle("Whisper writes text over breathing and silence; ja-whisper-guard removes it and keeps the speech",
                 x=0.03, ha="left", fontsize=15, color=INK)
    fig.text(0.03, 0.015, "Synthetic signal and Whisper-like segments written for illustration (ご視聴ありがとうございました, "
             "ええええ and アーメン were seen in the evaluation).\nThe right column is the actual output of the library: display words (bunsetsu) and line "
             "times.",
             fontsize=10.5, color=INK2)
    fig.savefig(OUT / "hero.png")
    plt.close(fig)


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.6), dpi=DPI)
    ax.set_xlim(0, 12)
    ax.set_ylim(0.4, 6.0)
    ax.axis("off")
    w, h, gap = 2.15, 1.0, 0.28
    xs = [0.05 + i * (w + gap) for i in range(5)]

    def box(x, y, title, sub, model=False):
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=ACCENT if model else INK2,
                               lw=2.2 if model else 1.2))
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center", fontsize=12.5, color=INK, weight="bold")
        ax.text(x + w / 2, y + 0.33, sub, ha="center", va="center", fontsize=11, color=INK2, linespacing=1.25)

    def path(points):
        xs_, ys_ = zip(*points)
        ax.plot(xs_, ys_, color=INK2, lw=1.3)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.3))

    ytop, ymid, ybot = 4.35, 2.85, 0.95
    box(xs[0], ymid, "Audio", "16 kHz mono")
    box(xs[1], ytop, "Windowed VAD", "Silero, 8 s windows, 4 s hop,\nstate reset per window", model=True)
    box(xs[1], ymid, "Whisper pass 1", "whole file", model=True)
    box(xs[2], ymid, "Filters", "phrases, no_speech,\nlogprob, repetition", )
    box(xs[3], ymid, "Uncovered speech", "VAD regions with\n< 30 % kept text")
    box(xs[4], ymid, "Whisper pass 2", "those regions only,\nno_speech_prob < 0.6", model=True)
    path([(xs[0] + w, ymid + h / 2), (xs[1], ymid + h / 2)])
    path([(xs[0] + w / 2, ymid + h), (xs[0] + w / 2, ytop + h / 2), (xs[1], ytop + h / 2)])
    for i in (1, 2, 3):
        path([(xs[i] + w, ymid + h / 2), (xs[i + 1], ymid + h / 2)])
    path([(xs[1] + w, ytop + h / 2), (xs[3] + w / 2, ytop + h / 2), (xs[3] + w / 2, ymid + h)])

    box(xs[0], ybot, "Filters", "pass 1 + pass 2\nsegments")
    box(xs[1], ybot, "Display words", "SudachiPy bunsetsu\n今日は / いい / 天気")
    box(xs[2], ybot, "Timing snap", "10 ms RMS,\n14 dB below peak")
    box(xs[3], ybot, "Non-speech words", "あっ, はぁ, んっ runs;\ninterjections kept")
    box(xs[4], ybot, "Lines + names", "8-20 chars per line,\nname candidates")
    ymidway = (ymid + ybot + h) / 2
    path([(xs[4] + w / 2, ymid), (xs[4] + w / 2, ymidway), (xs[0] + w / 2, ymidway), (xs[0] + w / 2, ybot + h)])
    for i in range(4):
        path([(xs[i] + w, ybot + h / 2), (xs[i + 1], ybot + h / 2)])

    ax.text(0.05, 5.7, "Pipeline (mode = hybrid)", fontsize=15, color=INK, va="center")
    ax.text(xs[3] - 0.1, ytop + h / 2 + 0.12, "speech regions", fontsize=11, color=INK2, ha="right", va="bottom")
    ax.text(xs[0], ybot - 0.3, "Bottom row = postprocess(): runs on the output of any Whisper (faster-whisper, "
            "openai-whisper, dicts) without a model", fontsize=11.5, color=INK2, ha="left", va="center")
    ax.add_patch(Rectangle((xs[2] + 0.05, 5.6), 0.35, 0.2, facecolor="white", edgecolor=ACCENT, lw=2.2))
    ax.text(xs[2] + 0.5, 5.7, "needs a model", va="center", fontsize=11.5, color=INK)
    ax.add_patch(Rectangle((xs[3] + 0.4, 5.6), 0.35, 0.2, facecolor="white", edgecolor=INK2, lw=1.2))
    ax.text(xs[3] + 0.85, 5.7, "pure function (numpy, SudachiPy)", va="center", fontsize=11.5, color=INK)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    fig.savefig(OUT / "pipeline.png")
    plt.close(fig)


def _bars(ax, labels, before, after, names, fmt, title, ymax):
    xi = np.arange(len(labels))
    bw = 0.36
    b1 = ax.bar(xi - bw / 2 - 0.02, before, bw, color=LIGHT, label=names[0])
    b2 = ax.bar(xi + bw / 2 + 0.02, after, bw, color=ACCENT, label=names[1])
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + ymax * 0.02, fmt(r.get_height()), ha="center",
                    va="bottom", fontsize=11.5, color=INK)
    ax.set_xticks(xi, labels)
    ax.set_ylim(0, ymax)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=10)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=11, loc="upper left")


def results() -> None:
    """Numbers measured in docs/evaluation.md (faster-whisper large-v3 int8_float16, synthetic test mixes)."""
    fig = plt.figure(figsize=(12, 8.4), dpi=DPI)
    gs = fig.add_gridspec(2, 6, hspace=0.5, wspace=1.4, left=0.06, right=0.985, top=0.87, bottom=0.07)
    a = fig.add_subplot(gs[0, 0:2])
    _bars(a, ["easy", "hard"], [0.230, 0.327], [0.066, 0.136], ["filters off", "filters on"],
          lambda v: f"{v:.3f}", "CER (hybrid)", 0.45)
    b = fig.add_subplot(gs[0, 2:4])
    _bars(b, ["easy", "hard"], [95, 95], [0, 3], ["filters off", "filters on"], lambda v: f"{v:.0f}",
          "Hallucinated characters", 165)
    c = fig.add_subplot(gs[0, 4:6])
    _bars(c, ["3 mixes"], [0.309], [0.079], ["Whisper times", "after snap"], lambda v: f"{v:.3f} s",
          "Word timing error, median", 0.52)
    d = fig.add_subplot(gs[1, 0:3])
    mixes = ["clean", "easy", "hard"]
    vals = {"whole file": [0.053, 0.071, 0.226], "VAD chunks": [0.065, 0.104, 0.153],
            "hybrid": [0.053, 0.066, 0.136]}
    colors = {"whole file": LIGHT, "VAD chunks": GRAY, "hybrid": ACCENT}
    xi = np.arange(3)
    bw = 0.26
    for k, (name, v) in enumerate(vals.items()):
        bars = d.bar(xi + (k - 1) * (bw + 0.02), v, bw, color=colors[name], label=name)
        for r in bars:
            d.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.005, f"{r.get_height():.3f}", ha="center",
                   va="bottom", fontsize=10.5, color=INK)
    d.set_xticks(xi, mixes)
    d.set_ylim(0, 0.3)
    d.set_title("CER by input mode (filters on)", loc="left", fontsize=13, color=INK, pad=10)
    d.grid(axis="y", color="#eeeeee", lw=0.8)
    d.set_axisbelow(True)
    d.legend(frameon=False, fontsize=11, loc="upper left")
    e = fig.add_subplot(gs[1, 3:6])
    _bars(e, ["easy", "hard"], [0.693, 0.470], [0.838, 0.745], ["state never reset", "reset per 8 s window"],
          lambda v: f"{v:.3f}", "Silero VAD speech-time recall (threshold 0.5)", 1.2)
    fig.suptitle("Measured on synthetic Japanese conversation mixes (TTS speech + synthesized non-speech sound),\n"
                 "faster-whisper large-v3 int8_float16, three mixes of 4.5 min", x=0.06, ha="left", fontsize=12.5,
                 color=INK2)
    fig.savefig(OUT / "results.png")
    plt.close(fig)


def vad_reset() -> None:
    sr = 16000
    fr = FRAME / sr
    dur = 32.0
    rng = np.random.default_rng(5)
    # control signal for the toy model: 0.2 = speech, 0.05 = voiced non-speech sound, ~0 = silence
    ctrl = np.full(int(dur * sr), 0.001, np.float32)
    nv = (2.0, 18.0)
    sp = [(18.6, 22.0), (23.0, 26.5), (28.0, 30.5)]
    ctrl[int(nv[0] * sr): int(nv[1] * sr)] = 0.05
    for a, b in sp:
        ctrl[int(a * sr): int(b * sr)] = 0.2

    class Toy:
        """Toy recurrent VAD: after 4 s of voiced non-speech sound it locks into 'no speech' until reset."""

        def reset(self):
            self.n = None

        def step(self, batch):
            r = np.sqrt((batch ** 2).mean(1))
            if self.n is None:
                self.n = np.zeros(len(batch))
            self.n += (r > 0.02) & (r < 0.1)
            p = np.where(r >= 0.1, 0.92, np.where(r > 0.02, 0.4, 0.03))
            return np.where(self.n * fr > 4.0, p * 0.06, p).astype(np.float32)

    m = Toy()
    plain = windowed_probs(ctrl, m.step, m.reset, window_sec=1e6, hop_sec=1e6, sr=sr)
    win = windowed_probs(ctrl, m.step, m.reset, window_sec=8, hop_sec=4, sr=sr)
    tt = np.arange(len(plain)) * fr

    ws = 4000
    x = 0.004 * rng.standard_normal(int(dur * ws))
    x[int(nv[0] * ws): int(nv[0] * ws) + int((nv[1] - nv[0]) * ws)] += _nonspeech(rng, *nv, ws)
    for a, b in sp:
        x[int(a * ws): int(a * ws) + int((b - a) * ws)] += _syllables(rng, a, b, ws)

    fig = plt.figure(figsize=(12, 6.6), dpi=DPI)
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.1, 1.6], hspace=0.25, left=0.13, right=0.985, top=0.9,
                          bottom=0.15)
    ax0 = fig.add_subplot(gs[0])
    ax0.plot(np.arange(len(x)) / ws, x, color=GRAY, lw=0.5)
    ax0.axvspan(*nv, color=LIGHT, alpha=0.45, lw=0)
    for a, b in sp:
        ax0.axvspan(a, b, color=ACCENT, alpha=0.10, lw=0)
    ax0.text(10, 0.55, "16 s of voiced non-speech sound (breathing, sighs)", ha="center", color=INK2, fontsize=12)
    ax0.text(24.5, 0.55, "speech", ha="center", color=ACCENT, fontsize=12)
    ax0.set_ylim(-0.6, 0.75)
    for s in ("left", "bottom"):
        ax0.spines[s].set_visible(False)
    ax0.set_yticks([])
    ax0.tick_params(labelbottom=False, bottom=False)
    ax0.set_ylabel("audio", rotation=0, ha="right", va="center", color=INK)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    for k, s in enumerate(np.arange(0, dur - 4, 4.0)):
        lane = k % 2
        ax1.add_patch(Rectangle((s, lane * 0.5 + 0.08), 8, 0.34, facecolor="white", edgecolor=INK2, lw=1))
        ax1.plot([s, s], [lane * 0.5 + 0.08, lane * 0.5 + 0.42], color=ACCENT, lw=2.5)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([])
    for s in ("left", "bottom"):
        ax1.spines[s].set_visible(False)
    ax1.tick_params(labelbottom=False, bottom=False)
    ax1.set_ylabel("8 s windows\n4 s hop", rotation=0, ha="right", va="center", color=INK)
    ax1.text(dur, 1.0, "blue tick = state reset", ha="right", va="bottom", color=ACCENT, fontsize=11)

    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    ax2.plot(tt, plain, color=GRAY, lw=2, label="one continuous run (state locks after the long non-speech sound)")
    ax2.plot(tt, win, color=ACCENT, lw=2, label="windows with reset, max over overlaps")
    ax2.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax2.text(0.2, 0.52, "threshold 0.5", color=INK2, fontsize=10.5, va="bottom")
    ax2.set_ylim(0, 1.25)
    ax2.set_xlim(0, dur)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_ylabel("speech\nprobability", rotation=0, ha="right", va="center", color=INK)
    ax2.set_xlabel("time (s)")
    ax2.legend(frameon=False, fontsize=11, loc="upper left", ncols=1)
    fig.suptitle("Silero VAD with the recurrent state reset every window", x=0.13, ha="left", fontsize=15, color=INK)
    fig.text(0.13, 0.02, "Schematic: synthetic signal and a toy recurrent model. Measured with Silero VAD: one sentence "
             "after 16 s of non-speech sound had\nmean probability 0.05 in a continuous run and 0.56 after a reset; "
             "speech-time recall 0.693 -> 0.838 (easy), 0.470 -> 0.745 (hard).", fontsize=10.5, color=INK2)
    fig.savefig(OUT / "vad_reset.png")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _font()
    hero()
    pipeline()
    results()
    vad_reset()
    print("\n".join(str(p) for p in sorted(OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
