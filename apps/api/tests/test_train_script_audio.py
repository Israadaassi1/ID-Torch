"""Audio trainer (R4.8): the real generated TRAIN_AUDIO script as a
subprocess, real torch, synthetic clips on disk — no DB, no Celery.

The learning test is the one that matters: two classes that differ only in
pitch are separable from a log-mel spectrogram and not from much else, so if
the features were wrong (a transposed spectrogram, a filterbank covering the
wrong band, clips cut to nothing) validation accuracy would sit at chance.
"""

import io
import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from studio_ir import render_model_code

from studio_api.mlmodels.templates import audio_classification_cnn
from studio_api.training.train_script import TRAIN_AUDIO, TRAIN_IMAGE, _derive

FIXTURES = Path(__file__).parent / "fixtures" / "media"
N_MELS, FRAMES = 32, 51  # 0.5 s at the trainer's 10 ms hop


def tone(freq: float, seconds: float = 0.5, rate: int = 16000, amp: float = 0.5,
         channels: int = 1, phase: float = 0.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        frames = bytearray()
        for i in range(int(seconds * rate)):
            v = int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate + phase))
            frames += struct.pack("<h", v) * channels
        out.writeframes(bytes(frames))
    return buffer.getvalue()


def workspace(tmp_path: Path, clips: dict[str, bytes], **config: Any) -> Path:
    ir = audio_classification_cnn(n_mels=N_MELS, frames=FRAMES, num_classes=2)
    (tmp_path / "train.py").write_text(TRAIN_AUDIO, encoding="utf-8")
    (tmp_path / "model.py").write_text(render_model_code(ir), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({
            "entrypoint": f"model.py:{ir.name}",
            "classes": ["high", "low"],
            "input_shape": [1, N_MELS, FRAMES],
            "epochs": 6, "batch_size": 8, "lr": 3e-3, "val_fraction": 0.25, "seed": 7,
            **config,
        }),
        encoding="utf-8",
    )
    for name, data in clips.items():
        path = tmp_path / "audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return tmp_path


def run(path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, STUDIO_METRICS_FILE=str(path / "metrics.jsonl"))
    return subprocess.run(
        [sys.executable, "train.py"], cwd=path, env=env,
        capture_output=True, text=True, timeout=180,
    )


def metric(path: Path, name: str) -> list[float]:
    lines = (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["value"] for line in lines if json.loads(line)["name"] == name]


def two_pitch_clips(n_per_class: int = 16) -> dict[str, bytes]:
    """Low (150-300 Hz) vs high (2-4 kHz) tones, at varied pitch, loudness,
    phase, sample rate and channel count, so only pitch separates them."""
    clips: dict[str, bytes] = {}
    for i in range(n_per_class):
        rate = (16000, 22050, 8000)[i % 3]
        channels = 1 + i % 2
        amp, phase = 0.2 + 0.05 * (i % 8), i * 0.7
        clips[f"low/{i}.wav"] = tone(150 + 10 * i, rate=rate, amp=amp, channels=channels,
                                     phase=phase)
        high = 2000 + 120 * i
        clips[f"high/{i}.wav"] = tone(min(high, rate / 2 - 200), rate=rate, amp=amp,
                                      channels=channels, phase=phase)
    return clips


def test_audio_trainer_learns_pitch_from_log_mel_features(tmp_path: Path) -> None:
    path = workspace(tmp_path, two_pitch_clips())
    result = run(path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "training complete" in result.stdout
    assert max(metric(path, "accuracy")) >= 0.9
    assert (path / "outputs" / "best.pt").exists()
    summary = json.loads((path / "outputs" / "summary.json").read_text(encoding="utf-8"))
    assert summary["best"]["name"] == "val_accuracy"


def test_audio_trainer_writes_its_feature_recipe(tmp_path: Path) -> None:
    path = workspace(tmp_path, two_pitch_clips(4), epochs=1)
    assert run(path).returncode == 0
    recipe = json.loads((path / "outputs" / "audio_features.json").read_text(encoding="utf-8"))
    assert recipe == {
        "feature": "log_mel", "sample_rate": 16000, "n_fft": 400, "hop_length": 160,
        "window": "hann", "center": True, "n_mels": N_MELS, "frames": FRAMES,
        "mel_scale": "htk", "log_offset": 1e-6, "normalization": "per_clip_standardize",
        "classes": ["high", "low"],
    }


def test_non_wav_clips_are_skipped_and_counted_not_trained_around(tmp_path: Path) -> None:
    clips = two_pitch_clips(4)
    clips["low/extra.flac"] = (FIXTURES / "tone.flac").read_bytes()
    clips["high/extra.mp3"] = (FIXTURES / "tone_cbr.mp3").read_bytes()
    path = workspace(tmp_path, clips, epochs=1)
    result = run(path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "skipped 2 clip(s) that are not PCM WAV" in result.stdout


def test_a_dataset_with_no_wav_fails_with_an_actionable_message(tmp_path: Path) -> None:
    flac = (FIXTURES / "tone.flac").read_bytes()
    path = workspace(tmp_path, {"low/a.flac": flac, "high/b.flac": flac})
    result = run(path)
    assert result.returncode != 0
    assert "no PCM WAV clips found" in result.stderr
    assert "converted to WAV" in result.stderr


def test_stratified_splits_apply_to_audio_too(tmp_path: Path) -> None:
    splits = {"seed": 1, "fractions": {"train": 0.75, "val": 0.25}, "strategy": "stratified"}
    path = workspace(tmp_path, two_pitch_clips(4), epochs=1, splits=splits)
    result = run(path)
    assert result.returncode == 0, result.stderr[-2000:]


def test_audio_trainer_resumes_from_its_saved_optimizer_state(tmp_path: Path) -> None:
    import torch

    path = workspace(tmp_path, two_pitch_clips(4), epochs=1)
    assert run(path).returncode == 0
    (path / "outputs" / "last.pt").rename(path / "resume.pt")
    (path / "outputs" / "optimizer.pt").rename(path / "resume_optimizer.pt")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    (path / "config.json").write_text(
        json.dumps({**config, "epochs": 2, "start_epoch": 1}), encoding="utf-8"
    )
    result = run(path)
    assert result.returncode == 0, result.stderr[-2000:]
    assert "epoch 2/2" in result.stdout
    state = torch.load(path / "outputs" / "optimizer.pt", weights_only=True)
    # One training batch per epoch; a cold restart would count 1, not 2.
    assert {float(s["step"]) for s in state["optimizer"]["state"].values()} == {2.0}


# --- Feature functions in isolation ------------------------------------------


@pytest.fixture
def trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """TRAIN_AUDIO's module namespace, loaded the way the subprocess loads
    it (it reads ./config.json at import), minus running main()."""
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, Any] = {"__name__": "train_audio"}
    exec(compile(TRAIN_AUDIO, "train.py", "exec"), namespace)  # noqa: S102 — our template
    return namespace


def test_mel_filterbank_puts_a_tone_in_the_band_centred_on_it(trainer: dict[str, Any]) -> None:
    rate, n_fft, n_mels = 16000, 400, 40
    bank = trainer["mel_filterbank"](n_mels, n_fft, rate)
    assert bank.shape == (n_mels, n_fft // 2 + 1)
    assert (bank >= 0).all() and (bank <= 1 + 1e-6).all()
    # Every filter has some support; together they cover everything above DC.
    assert (bank.max(axis=1) > 0).all()
    assert (bank[:, 1:].sum(axis=0) > 0).all()
    edges_mel = np.linspace(0, 2595 * np.log10(1 + (rate / 2) / 700), n_mels + 2)
    centres = 700 * (10 ** (edges_mel[1:-1] / 2595) - 1)
    for hz in (300.0, 1000.0, 4000.0):
        bin_index = round(hz * n_fft / rate)
        assert abs(centres[int(bank[:, bin_index].argmax())] - hz) < 0.15 * hz + 60


def test_log_mel_shape_padding_and_resampling(trainer: dict[str, Any]) -> None:
    bank = trainer["mel_filterbank"](N_MELS, 400, 16000)
    short = np.zeros(100, dtype=np.float32)  # far shorter than a clip: zero-padded
    long = np.random.default_rng(0).standard_normal(16000 * 3).astype(np.float32)  # cropped
    for x in (short, long):
        features = trainer["log_mel"](x, N_MELS, FRAMES, bank, 400, 160)
        assert tuple(features.shape) == (1, N_MELS, FRAMES)
        assert np.isfinite(features.numpy()).all()
    resampled = trainer["resample"](np.ones(8000, dtype=np.float32), 8000, 16000)
    assert len(resampled) == 16000


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_read_wav_mono_decodes_every_pcm_width(
    trainer: dict[str, Any], tmp_path: Path, width: int
) -> None:
    scale = (1 << (8 * width - 1)) - 1
    frames = bytearray()
    for value in (0.5, -0.5, 1.0, -1.0):
        level = round(value * scale)
        sample = bytes([level + 128]) if width == 1 else level.to_bytes(width, "little",
                                                                          signed=True)
        frames += sample * 2  # stereo, both channels equal
    path = tmp_path / f"w{width}.wav"
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(width)
        out.setframerate(8000)
        out.writeframes(bytes(frames))
    samples, rate = trainer["read_wav_mono"](path)
    assert rate == 8000
    assert samples == pytest.approx([0.5, -0.5, 1.0, -1.0], abs=1 / 64)


def test_derivation_fails_loudly_if_an_anchor_moves() -> None:
    with pytest.raises(RuntimeError, match="expected 1"):
        _derive(TRAIN_IMAGE, [("this anchor is not in the image trainer", "")])


# --- Executor extraction ------------------------------------------------------


async def test_fetch_dataset_media_extracts_audio_by_class_and_refuses_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Storage stubbed, so this runs without MinIO; the DB-backed
    test_training.py covers the same guard for images against real storage."""
    import zipfile
    from types import SimpleNamespace

    from studio_api.datasets.media import AUDIO_EXTENSIONS
    from studio_api.storage import service as storage
    from studio_api.training import executor

    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("speech/deep/yes/a.wav", tone(300))  # nested: class is "yes"
        zf.writestr("speech/no/b.flac", b"flac")  # extracted; the trainer counts it
        zf.writestr("speech/no/cover.png", b"png")  # not audio: left out
        zf.writestr("speech/../evil.wav", b"evil")  # traversal: refused

    async def list_keys(bucket: str, prefix: str) -> list[str]:
        return [f"{prefix}/data.zip"]

    import shutil

    async def download_to(bucket: str, key: str, dest: str) -> None:
        shutil.copyfile(archive, dest)

    monkeypatch.setattr(storage, "list_keys", list_keys)
    monkeypatch.setattr(storage, "download_to", download_to)
    dest = tmp_path / "ws" / "audio"
    await executor._fetch_dataset_media(
        SimpleNamespace(storage_prefix="p"),  # type: ignore[arg-type]
        dest,
        AUDIO_EXTENSIONS,
    )
    extracted = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert extracted == ["no/b.flac", "yes/a.wav"]
    assert not (tmp_path / "ws" / "evil.wav").exists()


# --- Prediction inspector: same features, same answers ----------------------


def _inspect(path: Path, clip: bytes, recipe: dict[str, Any] | None = None) -> dict[str, Any]:
    import base64
    import shutil

    from studio_api.explain.predict_script import PREDICT_SCRIPT

    shutil.copyfile(path / "outputs" / "best.pt", path / "checkpoint.pt")
    if recipe is None:
        recipe = json.loads((path / "outputs" / "audio_features.json").read_text("utf-8"))
    (path / "predict_runner.py").write_text(PREDICT_SCRIPT, encoding="utf-8")
    (path / "inputs.json").write_text(
        json.dumps({
            "mode": "audio", "entrypoint": "model.py:AudioClassifier",
            "audio_base64": base64.b64encode(clip).decode(), "recipe": recipe,
        }),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "predict_runner.py"], cwd=path, capture_output=True, text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    payload: dict[str, Any] = json.loads((path / "result.json").read_text(encoding="utf-8"))
    return payload


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = workspace(tmp_path_factory.mktemp("trained"), two_pitch_clips(), epochs=8)
    result = run(path)
    assert result.returncode == 0, result.stderr[-2000:]
    return path


def test_inspector_classifies_unseen_clips_with_the_trained_model(trained: Path) -> None:
    """New pitches, a sample rate and channel count the clips don't share,
    through the real predict script: it must agree with what was learned."""
    for freq, expected in ((210, "low"), (3100, "high")):
        result = _inspect(trained, tone(freq, rate=44100, channels=2, amp=0.4))
        assert result["predicted_class"] == expected, result
        assert result["classes"] == ["high", "low"]
        assert sum(result["probabilities"]) == pytest.approx(1.0, abs=1e-3)


def test_inspector_computes_exactly_the_features_the_trainer_trained_on(
    trained: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real risk of two scripts: a spectrogram computed one way at
    training and another at prediction doesn't fail, it's silently wrong.
    The trainer's own dataset tensor must equal what the inspector builds
    from the recipe the trainer wrote."""
    import runpy

    import torch

    from studio_api.explain.predict_script import PREDICT_SCRIPT

    monkeypatch.chdir(trained)
    trainer = runpy.run_path(str(trained / "train.py"), run_name="loaded_for_testing")
    dataset = trainer["AudioFolderDataset"]("audio", ["high", "low"], [1, N_MELS, FRAMES])
    index = next(i for i, (p, _label) in enumerate(dataset.items) if p.name == "3.wav")
    trained_on, _label = dataset[index]

    (trained / "inputs.json").write_text("{}", encoding="utf-8")
    script = trained / "predict_runner.py"
    script.write_text(PREDICT_SCRIPT, encoding="utf-8")
    inspector = runpy.run_path(str(script), run_name="loaded_for_testing")
    recipe = json.loads((trained / "outputs" / "audio_features.json").read_text("utf-8"))
    samples, rate = inspector["read_wav_mono"](str(dataset.items[index][0]))
    rebuilt = inspector["log_mel"](
        inspector["resample"](samples, rate, recipe["sample_rate"]),
        recipe["n_mels"], recipe["frames"],
        inspector["mel_filterbank"](recipe["n_mels"], recipe["n_fft"], recipe["sample_rate"]),
        recipe["n_fft"], recipe["hop_length"],
    )
    assert torch.equal(trained_on, rebuilt)


def test_inspector_rejects_a_non_wav_clip_as_a_validation_error(trained: Path) -> None:
    result = _inspect(trained, (FIXTURES / "tone.flac").read_bytes())
    assert result["validation_error"] is True
    assert "PCM WAV" in result["error"]


def test_inspector_refuses_a_feature_recipe_it_cannot_reproduce(trained: Path) -> None:
    recipe = json.loads((trained / "outputs" / "audio_features.json").read_text("utf-8"))
    result = _inspect(trained, tone(300), {**recipe, "feature": "mfcc"})
    assert result["validation_error"] is True
    assert "feature='mfcc'" in result["error"]
