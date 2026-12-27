"""The audio feature pipeline, as source text (R4.8).

Both the audio trainer (`train_script.py::TRAIN_AUDIO`) and the prediction
inspector (`explain/predict_script.py`) are standalone scripts that run in
the sandbox and may import nothing from `studio_api`, so this cannot be an
ordinary module they import. It is one block of source that both scripts
include verbatim instead — the reason being that a spectrogram computed one
way at training time and another way at prediction time does not fail, it
silently makes every prediction wrong. A test runs both scripts' copies on
the same clip and requires identical tensors.

Every parameter is explicit (no module globals), and imports are local, so
the block drops into either script unchanged.
"""

AUDIO_FEATURES_SOURCE = r'''

def read_wav_mono(source):
    """Float32 samples in [-1, 1], channels averaged, and the file's rate,
    from a path or a binary file object; None for anything the stdlib
    can't decode (float or compressed WAV, FLAC/MP3 under any name)."""
    import os
    import wave

    import numpy as np

    if isinstance(source, os.PathLike):  # wave.open takes str or a file, not Path
        source = os.fspath(source)
    try:
        with wave.open(source, "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError, OSError):
        return None
    if width not in (1, 2, 3, 4) or channels < 1 or rate <= 0:
        return None
    raw = raw[: len(raw) - len(raw) % (width * channels)]
    if width == 1:
        x = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32)
    else:
        x = np.frombuffer(raw, dtype=f"<i{width}").astype(np.float32)
    x /= float(1 << (8 * width - 1))
    return x.reshape(-1, channels).mean(axis=1), rate


def resample(x, src_rate, dst_rate):
    import numpy as np

    if src_rate == dst_rate or len(x) == 0:
        return x
    n = max(1, int(round(len(x) * dst_rate / src_rate)))
    return np.interp(
        np.arange(n) * (src_rate / dst_rate), np.arange(len(x)), x
    ).astype(np.float32)


def mel_filterbank(n_mels, n_fft, sample_rate):
    """HTK-style triangular filters, [n_mels, n_fft // 2 + 1], spanning 0 Hz
    to Nyquist evenly on the mel scale."""
    import numpy as np

    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    edges_mel = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2)
    edges = 700.0 * (10 ** (edges_mel / 2595.0) - 1.0)
    bank = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        rising = (bins - lo) / max(mid - lo, 1e-9)
        falling = (hi - bins) / max(hi - mid, 1e-9)
        bank[m] = np.clip(np.minimum(rising, falling), 0.0, None)
    return bank


def log_mel(x, n_mels, frames, bank, n_fft, hop):
    """[1, n_mels, frames], standardized per clip. The clip is cut or
    zero-padded to exactly (frames - 1) * hop samples, which a centred STFT
    turns into exactly `frames` columns."""
    import numpy as np
    import torch

    length = (frames - 1) * hop
    x = x[:length]
    if len(x) < length:
        x = np.pad(x, (0, length - len(x)))
    spec = torch.stft(
        torch.from_numpy(np.ascontiguousarray(x)), n_fft=n_fft, hop_length=hop,
        window=torch.hann_window(n_fft), center=True, return_complex=True,
    ).abs() ** 2
    mel = torch.log(torch.from_numpy(bank) @ spec + 1e-6)
    mel = (mel - mel.mean()) / (mel.std() + 1e-5)
    return mel.unsqueeze(0).float()
'''
