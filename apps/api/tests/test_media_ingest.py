"""Audio, video and single-file ingest, plus token statistics (R4.2).

Pure: real files on disk through `analyze_file` and `profile_file`, the two
halves of the ingest job, so these run without Postgres or MinIO. The media
fixtures are the ffmpeg-generated ones `test_media.py` pins to ffprobe.
"""

import io
import re
import wave
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from studio_api.datasets import ingest, profilers
from studio_api.datasets.service import ALLOWED_EXTENSIONS
from studio_api.models import Modality
from studio_api.training.train_script import TRAIN_TEXT

FIXTURES = Path(__file__).parent / "fixtures" / "media"


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def silent_wav(seconds: float, rate: int = 8000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


def png(width: int = 6, height: int = 4) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (0, 128, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def write_zip(tmp_path: Path, entries: dict[str, bytes]) -> Path:
    path = tmp_path / "data.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


Ingested = tuple[Modality, int, dict[str, Any], dict[str, Any], list[Any], list[Any]]


def ingest_file(path: Path) -> Ingested:
    modality, count, schema = ingest.analyze_file(path)
    summary, findings, charts = ingest.profile_file(modality, path, schema)
    return modality, count, schema, summary, findings, charts


def kinds(findings: list[dict[str, Any]]) -> set[str]:
    return {f["kind"] for f in findings}


def chart(charts: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    return next((c for c in charts if c["key"] == key), None)


# --- Upload allow-list ------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["a.wav", "a.mp3", "a.flac", "a.mp4", "a.mov", "a.webm", "a.mkv", "a.png", "a.gif"],
)
def test_every_uploadable_media_type_is_one_ingest_can_read(tmp_path: Path, name: str) -> None:
    """The bug this closes: the upload allow-list accepted .wav/.mp3/.flac/
    .mp4 and single images, and ingest then rejected every one of them."""
    assert Path(name).suffix in ALLOWED_EXTENSIONS
    path = tmp_path / name
    path.write_bytes(png() if path.suffix in ingest.IMAGE_EXTENSIONS else b"not a real header")
    ingest.analyze_file(path)  # must not raise "Unsupported dataset file type"


WEB_UPLOAD_TS = Path(__file__).parents[2] / "web" / "src" / "lib" / "upload.ts"


@pytest.mark.skipif(not WEB_UPLOAD_TS.exists(), reason="web app not checked out alongside")
def test_web_file_picker_accepts_exactly_what_the_api_allows() -> None:
    source = WEB_UPLOAD_TS.read_text(encoding="utf-8")
    block = re.search(r"DATASET_EXTENSIONS = \[(.*?)\] as const", source, re.DOTALL)
    assert block is not None, "upload.ts no longer declares DATASET_EXTENSIONS"
    assert set(re.findall(r'"(\.[a-z0-9]+)"', block.group(1))) == ALLOWED_EXTENSIONS


# --- Single files -------------------------------------------------------------


def test_single_wav_file_is_a_one_clip_audio_dataset(tmp_path: Path) -> None:
    path = tmp_path / "tone.wav"
    path.write_bytes(fixture("tone.wav"))
    modality, count, schema, summary, findings, _charts = ingest_file(path)

    assert (modality, count) == (Modality.audio, 1)
    assert schema == {"kind": "audio_file", "format": "wav"}
    assert summary["profiled_audio"] == 1
    assert summary["unprobed"] == 0
    assert summary["total_duration_seconds"] == pytest.approx(0.5)
    assert summary["sample_rates"] == {"16000": 1}
    assert summary["channels"] == {"1": 1}
    assert summary["codecs"] == {"pcm": 1}
    assert findings == []


def test_single_video_file_reports_resolution_and_frame_rate(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    path.write_bytes(fixture("clip.mp4"))
    modality, count, schema, summary, findings, charts = ingest_file(path)

    assert (modality, count) == (Modality.video, 1)
    assert schema == {"kind": "video_file", "format": "mp4"}
    assert summary["profiled_videos"] == 1
    assert summary["resolutions"] == {"32x24": 1}
    assert summary["frame_rate"]["mean"] == pytest.approx(10.0)
    assert summary["codecs"] == {"h264": 1}
    assert findings == []
    assert chart(charts, "resolutions") is not None


def test_unreadable_media_header_still_ingests_and_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "mystery.mp3"
    path.write_bytes(b"\x00" * 512)
    modality, count, _schema, summary, findings, _charts = ingest_file(path)

    assert (modality, count) == (Modality.audio, 1)
    assert summary["unprobed"] == 1
    assert summary["total_duration_seconds"] is None
    unprobed = next(f for f in findings if f["kind"] == "unprobed_media")
    assert unprobed["severity"] == "info"
    assert ".mp3" in unprobed["message"]


def test_single_image_file_is_a_one_sample_image_dataset(tmp_path: Path) -> None:
    path = tmp_path / "photo.png"
    path.write_bytes(png(6, 4))
    modality, count, schema, summary, _findings, charts = ingest_file(path)

    assert (modality, count) == (Modality.image, 1)
    assert schema == {"kind": "image_file", "format": "png", "width": 6, "height": 4, "mode": "RGB"}
    assert summary["profiled_images"] == 1
    assert summary["width"] == {"min": 6.0, "max": 6.0, "mean": 6.0}
    assert chart(charts, "image_gallery") is not None


def test_undecodable_single_image_fails_ingest_with_a_clear_message(tmp_path: Path) -> None:
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"\xff\xd8 definitely not a jpeg")
    with pytest.raises(ingest.IngestError, match="Could not decode image"):
        ingest.analyze_file(path)


# --- Folder-per-class archives ----------------------------------------------


def test_audio_folder_zip_profiles_every_clip_and_flags_inconsistencies(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path,
        {
            "speech/a.wav": fixture("tone.wav"),  # 16 kHz mono, 0.5 s
            "speech/b.wav": fixture("tone.wav"),  # byte-identical to a.wav
            "speech/long.wav": silent_wav(5.0),  # 8 kHz mono, 5 s
            "music/c.flac": fixture("tone.flac"),  # 22.05 kHz stereo, 0.5 s
            "music/d.mp3": fixture("tone_cbr.mp3"),  # 22.05 kHz mono, 1 s
            "music/junk.wav": b"RIFF....garbage",
            "README.txt": b"labels are folder names",
        },
    )
    modality, count, schema, summary, findings, charts = ingest_file(path)

    assert (modality, count) == (Modality.audio, 6)
    assert schema["kind"] == "audio_folder"
    assert schema["class_counts"] == {"speech": 3, "music": 3}
    assert schema["other_files"] == 1
    assert summary["profiled_audio"] == 6
    assert summary["unprobed"] == 1
    assert summary["total_duration_seconds"] == pytest.approx(0.5 + 0.5 + 5.0 + 0.5 + 1.0)
    assert summary["sample_rates"] == {"16000": 2, "22050": 2, "8000": 1}
    assert summary["channels"] == {"1": 4, "2": 1}
    assert summary["duplicate_groups"] == 1
    assert kinds(findings) >= {
        "unprobed_media", "mixed_sample_rates", "mixed_channels", "duration_spread", "duplicates",
    }
    histogram = chart(charts, "hist_duration")
    assert histogram is not None and sum(histogram["counts"]) == 5
    assert chart(charts, "class_distribution") is not None


def test_consistent_audio_folder_has_no_warnings(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path,
        {
            f"{label}/{i}.wav": silent_wav(1.0 + i / 10 + offset)
            for offset, label in ((0.0, "yes"), (0.05, "no"))
            for i in range(3)
        },
    )
    _modality, _count, _schema, summary, findings, _charts = ingest_file(path)
    assert summary["sample_rates"] == {"8000": 6}
    assert findings == []


def test_video_folder_zip_flags_mixed_frame_rates_and_resolutions(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path,
        {
            "walk/a.mp4": fixture("clip.mp4"),  # 32x24 @ 10 fps
            "walk/b.mp4": fixture("clip_fast.mp4"),  # 32x24 @ 10 fps
            "run/c.webm": fixture("clip.webm"),  # 40x30 @ 12 fps
            "run/d.mkv": fixture("clip.mkv"),  # 40x30 @ 12 fps
        },
    )
    modality, count, schema, summary, findings, _charts = ingest_file(path)

    assert (modality, count) == (Modality.video, 4)
    assert schema["class_counts"] == {"walk": 2, "run": 2}
    assert summary["resolutions"] == {"32x24": 2, "40x30": 2}
    assert summary["codecs"] == {"h264": 3, "vp9": 1}
    assert summary["total_duration_seconds"] == pytest.approx(4.0)
    assert {"mixed_frame_rates", "mixed_resolutions"} <= kinds(findings)
    assert "duration_spread" not in kinds(findings)


def test_majority_media_kind_decides_a_mixed_archive(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path,
        {
            "a/1.wav": silent_wav(0.1),
            "a/2.wav": silent_wav(0.2),
            "b/3.wav": silent_wav(0.3),
            "a/cover.png": png(),
        },
    )
    modality, count, schema = ingest.analyze_file(path)
    assert (modality, count) == (Modality.audio, 3)
    # The minority image isn't trained on, so it's counted as "other".
    assert schema["other_files"] == 1


def test_image_folder_schema_is_unchanged(tmp_path: Path) -> None:
    """Training and explain read `classes`/`class_counts` off this schema,
    so the image-folder shape must not move while adding audio and video."""
    path = write_zip(tmp_path, {"cats/1.png": png(), "cats/2.png": png(), "dogs/1.png": png()})
    modality, count, schema = ingest.analyze_file(path)
    assert (modality, count) == (Modality.image, 3)
    assert schema == {
        "kind": "image_folder",
        "classes": ["cats", "dogs"],
        "class_counts": {"cats": 2, "dogs": 1},
        "other_files": 0,
    }


def test_archive_without_any_media_is_rejected(tmp_path: Path) -> None:
    path = write_zip(tmp_path, {"notes.txt": b"hello", "data.bin": b"\x00"})
    with pytest.raises(ingest.IngestError, match="no supported image, audio, or video"):
        ingest.analyze_file(path)


# --- Token statistics ---------------------------------------------------------


def _trainer_tokenize() -> Any:
    """train_script.py's own `tokenize`, executed from the template source
    the text trainer actually runs."""
    source = re.search(r"^def tokenize\(text\):\n(?:    .*\n)+", TRAIN_TEXT, re.MULTILINE)
    assert source is not None, "TRAIN_TEXT no longer defines tokenize(text)"
    namespace: dict[str, Any] = {"re": re}
    exec(source.group(0), namespace)  # noqa: S102 — our own template source
    return namespace["tokenize"]


@pytest.mark.parametrize(
    "text", ["Hello, World!", "it's 3:45pm — DON'T panic", "über café naïve", "a_b-c.d", "   "]
)
def test_profiler_tokenizer_matches_the_text_trainer(text: str) -> None:
    assert profilers._TRAINER_TOKEN.findall(text.lower()) == _trainer_tokenize()(text)


def test_plain_text_token_statistics(tmp_path: Path) -> None:
    path = tmp_path / "corpus.txt"
    path.write_text("The cat sat.\nthe CAT ran away\n\nA dog!\n", encoding="utf-8")
    modality, count, _schema, summary, _findings, charts = ingest_file(path)

    assert (modality, count) == (Modality.text, 3)
    assert summary["total_tokens"] == 9
    # the, cat, sat, ran, away, a, dog — case-folded like the trainer does
    assert summary["vocabulary_size"] == 7
    assert summary["tokens_per_line"] == {"min": 2.0, "max": 4.0, "mean": 3.0}
    top = chart(charts, "top_tokens")
    assert top is not None
    assert top["labels"][:2] == ["the", "cat"] and top["values"][:2] == [2.0, 2.0]
    assert chart(charts, "hist_tokens_per_line") is not None


def test_jsonl_is_profiled_on_its_text_field_not_the_raw_json(tmp_path: Path) -> None:
    path = tmp_path / "reviews.jsonl"
    path.write_text(
        '{"text": "great movie", "label": "pos"}\n'
        '{"text": "awful plot and acting", "label": "neg"}\n',
        encoding="utf-8",
    )
    _modality, _count, _schema, summary, _findings, _charts = ingest_file(path)
    assert summary["total_tokens"] == 6
    assert summary["chars_per_line"]["max"] == float(len("awful plot and acting"))


# --- Waveforms (R4.5) ---------------------------------------------------------


def pcm_wav(samples: list[float], width: int = 2, channels: int = 1, rate: int = 8000) -> bytes:
    """A WAV whose frames are `samples` (in [-1, 1], repeated per channel)
    encoded at `width` bytes per sample, the way `wave` writes them."""
    scale = (1 << (8 * width - 1)) - 1
    frames = bytearray()
    for value in samples:
        level = round(value * scale)
        if width == 1:
            encoded = bytes([level + 128])
        else:
            encoded = level.to_bytes(width, "little", signed=True)
        frames += encoded * channels
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(bytes(frames))
    return buffer.getvalue()


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wav_envelope_decodes_every_pcm_width_to_full_scale(width: int) -> None:
    # Half the clip at +0.5, half at -1: 24-bit needs real sign extension
    # to come out negative at all.
    samples = [0.5] * 400 + [-1.0] * 400
    envelope = profilers.wav_envelope(io.BytesIO(pcm_wav(samples, width=width)))
    assert envelope is not None
    peaks = envelope["peaks"]
    assert len(peaks) == profilers.WAVEFORM_BUCKETS
    tolerance = 1 / 64  # 8-bit has 128 steps per polarity
    assert peaks[0][0] == pytest.approx(0.5, abs=tolerance)
    assert peaks[-1][1] == pytest.approx(-1.0, abs=tolerance)
    assert envelope["duration_seconds"] == pytest.approx(0.1)
    assert envelope["truncated"] is False


def test_wav_envelope_spans_all_channels_and_caps_long_clips() -> None:
    long = pcm_wav([0.25] * 10, channels=2, rate=8000)
    envelope = profilers.wav_envelope(io.BytesIO(long))
    assert envelope is not None
    assert len(envelope["peaks"]) == 10  # never more buckets than frames
    assert envelope["peaks"][0] == pytest.approx([0.25, 0.25], abs=1e-3)

    over_cap = silent_wav(profilers.WAVEFORM_MAX_SECONDS + 5, rate=100)
    envelope = profilers.wav_envelope(io.BytesIO(over_cap))
    assert envelope is not None
    assert envelope["truncated"] is True
    assert envelope["duration_seconds"] == pytest.approx(profilers.WAVEFORM_MAX_SECONDS + 5)


@pytest.mark.parametrize("source", ["empty", "truncated", "tone.flac", "tone_cbr.mp3"])
def test_wav_envelope_declines_what_it_cannot_decode(source: str) -> None:
    # Parametrized by name: pytest puts the id in an environment variable,
    # and a fixture's raw bytes overflow Windows' 32 KiB limit for one.
    inline = {"empty": b"", "truncated": b"RIFF\x00\x00"}
    data = inline[source] if source in inline else fixture(source)
    assert profilers.wav_envelope(io.BytesIO(data)) is None


def test_audio_folder_gets_a_waveform_chart_sampled_per_class(tmp_path: Path) -> None:
    entries = {f"loud/{i}.wav": pcm_wav([0.9, -0.9] * (50 + i)) for i in range(4)}
    entries |= {f"quiet/{i}.wav": pcm_wav([0.1, -0.1] * (50 + i)) for i in range(3)}
    entries["compressed/a.mp3"] = fixture("tone_cbr.mp3")
    path = write_zip(tmp_path, entries)
    *_rest, charts = ingest_file(path)

    waveforms = chart(charts, "waveforms")
    assert waveforms is not None and waveforms["type"] == "waveform"
    clips = waveforms["clips"]
    per_class = Counter(c["label"] for c in clips)
    assert per_class == {"loud": 2, "quiet": 2}
    loud = next(c for c in clips if c["label"] == "loud")
    assert max(hi for _lo, hi in loud["peaks"]) == pytest.approx(0.9, abs=1e-3)
    # The MP3 class was sampled but can't be drawn — reported, not hidden.
    assert waveforms["undrawable"] == 1


def test_single_wav_gets_a_waveform_and_a_flac_folder_gets_none(tmp_path: Path) -> None:
    single = tmp_path / "tone.wav"
    single.write_bytes(fixture("tone.wav"))
    *_rest, charts = ingest_file(single)
    waveforms = chart(charts, "waveforms")
    assert waveforms is not None and waveforms["clips"][0]["sample_rate"] == 16000

    flac_only = write_zip(tmp_path, {"a/1.flac": fixture("tone.flac")})
    *_rest, charts = ingest_file(flac_only)
    assert chart(charts, "waveforms") is None


@pytest.mark.parametrize(
    ("copies", "message"),
    [
        (1, "1 audio file is a byte-identical copy of another."),
        (2, "2 audio files are byte-identical copies of others."),
    ],
)
def test_duplicate_message_agrees_with_its_count(
    tmp_path: Path, copies: int, message: str
) -> None:
    clip = fixture("tone.wav")
    path = write_zip(tmp_path, {f"a/{i}.wav": clip for i in range(copies + 1)})
    _m, _c, _s, _summary, findings, _charts = ingest_file(path)
    assert next(f for f in findings if f["kind"] == "duplicates")["message"] == message
