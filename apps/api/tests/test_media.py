"""Header probes for audio and video (R4.2, `datasets/media.py`).

Every fixture under `fixtures/media/` was generated with ffmpeg 9.0 from a
lavfi source (a 440 Hz sine, or `testsrc`), and each expected value below is
ffprobe's own answer for that file — the probes are pinned to the reference
tool, not to what the parser happens to return.
"""

import io
import random
import zipfile
from pathlib import Path

import pytest

from studio_api.datasets import media

FIXTURES = Path(__file__).parent / "fixtures" / "media"


def _probe(name: str) -> media.AudioInfo | media.VideoInfo | None:
    path = FIXTURES / name
    probe = media.probe_audio if path.suffix in media.AUDIO_EXTENSIONS else media.probe_video
    with path.open("rb") as fh:
        return probe(fh)


@pytest.mark.parametrize(
    ("name", "codec", "sample_rate", "channels", "bit_depth", "duration", "exact"),
    [
        ("tone.wav", "pcm", 16000, 1, 16, 0.5, True),
        ("tone.flac", "flac", 22050, 2, 16, 0.5, True),
        # Xing/Info + LAME tag: the encoder delay is subtracted, so this is
        # ffprobe's exact 1.000000.
        ("tone_cbr.mp3", "mp3", 22050, 1, None, 1.0, True),
        # VBR with no Xing tag: ffprobe counts 41 frames (-count_frames), and
        # 41 * 576 / 22050 is what the frame walk must reproduce. The old
        # first-frame-bitrate estimate read this file as 0.14 s.
        ("tone_noxing.mp3", "mp3", 22050, 1, None, 41 * 576 / 22050, False),
    ],
)
def test_audio_probe_matches_ffprobe(
    name: str,
    codec: str,
    sample_rate: int,
    channels: int,
    bit_depth: int | None,
    duration: float,
    exact: bool,
) -> None:
    info = _probe(name)
    assert isinstance(info, media.AudioInfo)
    assert info.codec == codec
    assert info.sample_rate == sample_rate
    assert info.channels == channels
    assert info.bit_depth == bit_depth
    assert info.duration_seconds == pytest.approx(duration, abs=1e-6)
    assert info.duration_exact is exact


@pytest.mark.parametrize(
    ("name", "codec", "width", "height", "frame_rate", "frame_count"),
    [
        # Written without faststart: `moov` follows `mdat`, so the probe has
        # to step over the payload to reach it.
        ("clip.mp4", "h264", 32, 24, 10.0, 10),
        ("clip_fast.mp4", "h264", 32, 24, 10.0, 10),
        ("clip.webm", "vp9", 40, 30, 12.0, None),
        ("clip.mkv", "h264", 40, 30, 12.0, None),
    ],
)
def test_video_probe_matches_ffprobe(
    name: str, codec: str, width: int, height: int, frame_rate: float, frame_count: int | None
) -> None:
    info = _probe(name)
    assert isinstance(info, media.VideoInfo)
    assert (info.codec, info.width, info.height) == (codec, width, height)
    assert info.duration_seconds == pytest.approx(1.0, abs=1e-6)
    assert info.frame_rate == pytest.approx(frame_rate)
    assert info.frame_count == frame_count


def test_moov_after_mdat_is_really_what_the_plain_mp4_fixture_exercises() -> None:
    plain = (FIXTURES / "clip.mp4").read_bytes()
    fast = (FIXTURES / "clip_fast.mp4").read_bytes()
    assert plain.find(b"moov") > plain.find(b"mdat")
    assert fast.find(b"moov") < fast.find(b"mdat")


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.iterdir()))
def test_probe_reads_a_zip_member_the_same_as_a_file(name: str) -> None:
    """Archive members arrive as `ZipExtFile`s, which is how ingest sees
    every file in a folder-per-class dataset."""
    data = (FIXTURES / name).read_bytes()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"class_a/{name}", data)
    probe = media.probe_audio if Path(name).suffix in media.AUDIO_EXTENSIONS else media.probe_video
    with zipfile.ZipFile(buffer) as zf, zf.open(f"class_a/{name}") as member:
        assert probe(member) == _probe(name)


def test_mp3_frame_walk_stops_at_an_id3v1_trailer() -> None:
    data = (FIXTURES / "tone_noxing.mp3").read_bytes() + b"TAG" + b"\0" * 125
    info = media.probe_audio(io.BytesIO(data))
    assert info is not None
    assert info.duration_seconds == pytest.approx(41 * 576 / 22050)


def test_dispatch_is_by_magic_bytes_not_extension() -> None:
    # An MP3 handed in under any name is still read as MP3.
    info = media.probe_audio(io.BytesIO((FIXTURES / "tone_cbr.mp3").read_bytes()))
    assert info is not None and info.codec == "mp3"
    # Audio bytes are not a video, and vice versa.
    assert media.probe_video(io.BytesIO((FIXTURES / "tone.wav").read_bytes())) is None
    assert media.probe_audio(io.BytesIO((FIXTURES / "clip.mp4").read_bytes())) is None


@pytest.mark.parametrize("data", [b"", b"RIFF", b"\x00" * 64, b"OggS" + b"\x00" * 60])
def test_unknown_or_empty_input_is_unprobed_not_an_error(data: bytes) -> None:
    assert media.probe_audio(io.BytesIO(data)) is None
    assert media.probe_video(io.BytesIO(data)) is None


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.iterdir()))
def test_truncated_and_corrupted_files_never_raise(name: str) -> None:
    """A user's upload can be anything; a bad header must come back as
    `None` (or partial info), never an exception that fails the ingest."""
    data = (FIXTURES / name).read_bytes()
    probe = media.probe_audio if Path(name).suffix in media.AUDIO_EXTENSIONS else media.probe_video
    rng = random.Random(name)
    cases = [data[:cut] for cut in range(0, len(data), max(1, len(data) // 200))]
    for _ in range(200):
        mutated = bytearray(data)
        for _ in range(rng.randint(1, 8)):
            mutated[rng.randrange(len(mutated))] = rng.randrange(256)
        cases.append(bytes(mutated))
    for case in cases:
        probe(io.BytesIO(case))
