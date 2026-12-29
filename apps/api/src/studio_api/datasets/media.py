"""Header-only probes for audio and video files (R4.2, FR-3.1, FR-3.3).

Dataset ingest needs *metadata* about media files — duration, sample rate,
channels, resolution, frame rate — not their decoded contents. Every format
below carries that in a fixed-layout header, so this module reads it with the
stdlib instead of taking a decoding dependency (`torchaudio`, `soundfile`,
PyAV, OpenCV), none of which this project declares today and all of which ship
large binary wheels for a job that is a few hundred bytes of struct unpacking.
The same call that was made for the TorchServe archive in `deploy/bundle.py`,
for the same reason, and with the same discipline: the layouts here were read
off files produced by **ffmpeg 8.0** and every field cross-checked against
**ffprobe**'s own answer, rather than written from memory.

The explicit tradeoff is coverage. These five containers are probed:

    WAV (RIFF/PCM)   sample rate, channels, bit depth, exact duration
    FLAC             sample rate, channels, bit depth, exact duration
    MP3              sample rate, channels, exact duration with a Xing/Info
                     + LAME tag, otherwise counted frame by frame
    MP4 / MOV / M4V  resolution, codec, exact duration, frame count, frame rate
    WebM / MKV       resolution, codec, exact duration, frame rate

Anything else (Ogg, Opus, AAC in ADTS, AVI, AV1 in IVF, ...) returns `None` and
is reported as unprobed rather than treated as a failure — the file still
counts toward the dataset, it just contributes no statistics. Adding a decoder
dependency later is a drop-in: the callers only consume `AudioInfo`/
`VideoInfo`.

Probes are forward-only so they work unchanged on a `zipfile.ZipExtFile`,
which is how archive members arrive. Nothing is held in memory but headers.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

# The tool whose output every layout below was verified against.
VERIFIED_AGAINST = "ffmpeg/ffprobe 8.0"

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac"}
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".webm", ".mkv"}

# A malformed file must not be able to spin a parse loop forever. Container
# walks are bounded by element count, and by how far they will skip ahead to
# find a trailing index (`moov` sits after `mdat` in anything not written
# "faststart", so reaching it means stepping over the media payload).
MAX_ELEMENTS = 20_000
MAX_SKIP_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class AudioInfo:
    """What a header can say about one audio file."""

    codec: str
    sample_rate: int | None = None
    channels: int | None = None
    bit_depth: int | None = None
    duration_seconds: float | None = None
    # False when the duration is inferred from the bitrate rather than read
    # from a sample count — a VBR MP3 without a Xing header, mainly.
    duration_exact: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "duration_seconds": self.duration_seconds,
            "duration_exact": self.duration_exact,
        }


@dataclass(frozen=True)
class VideoInfo:
    """What a header can say about one video file."""

    codec: str | None = None
    width: int | None = None
    height: int | None = None
    duration_seconds: float | None = None
    frame_rate: float | None = None
    frame_count: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "duration_seconds": self.duration_seconds,
            "frame_rate": self.frame_rate,
            "frame_count": self.frame_count,
        }


class _Cursor:
    """Forward-only reader over a binary stream.

    `read` is short-read tolerant (a `ZipExtFile` may hand back less than
    asked for), and `skip` prefers a real seek so stepping over a video's
    payload does not pull it into memory.
    """

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.offset = 0

    def read(self, count: int) -> bytes:
        chunks: list[bytes] = []
        remaining = count
        while remaining > 0:
            chunk = self._stream.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        self.offset += len(data)
        return data

    def read_exact(self, count: int) -> bytes | None:
        data = self.read(count)
        return data if len(data) == count else None

    def skip(self, count: int) -> bool:
        if count < 0 or count > MAX_SKIP_BYTES:
            return False
        if count == 0:
            return True
        try:
            if self._stream.seekable():
                self._stream.seek(count, 1)
                self.offset += count
                return True
        except (OSError, ValueError):
            return False
        return len(self.read(count)) == count


# --- Dispatch ---------------------------------------------------------------


def probe_audio(stream: BinaryIO) -> AudioInfo | None:
    """Read audio metadata, dispatching on magic bytes rather than the file
    name — a `.wav` holding an MP3 is a real thing people upload."""
    head = stream.read(12)
    if len(head) < 4:
        return None
    cursor = _Cursor(stream)
    cursor.offset = len(head)
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return _read_wav(cursor)
    if head[:4] == b"fLaC":
        return _read_flac(head, cursor)
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return _read_mp3(head, cursor)
    return None


def probe_video(stream: BinaryIO) -> VideoInfo | None:
    """Read video metadata, dispatching on magic bytes."""
    head = stream.read(12)
    if len(head) < 8:
        return None
    cursor = _Cursor(stream)
    cursor.offset = len(head)
    if head[4:8] == b"ftyp":
        return _read_isobmff(head, cursor)
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return _read_matroska(head, cursor)
    return None


# --- WAV (RIFF) -------------------------------------------------------------
#
# RIFF....WAVE then a chunk list. `fmt ` carries the format, `data` the
# samples; duration is data-chunk bytes over the byte rate. The chunks are
# walked rather than read at fixed offsets because ffmpeg writes a `LIST`
# INFO chunk between them, so `data` is not where a naive reader expects.


_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
# The extensible `fmt ` chunk is 40 bytes: the 16 standard ones, then cbSize,
# wValidBitsPerSample, dwChannelMask, and a 16-byte sub-format GUID whose
# first two bytes are the format tag the file would otherwise have carried.
_WAV_FMT_EXTENSIBLE_BYTES = 40


def _read_wav(cursor: _Cursor) -> AudioInfo | None:
    fmt: tuple[int, int, int, int, int] | None = None
    data_bytes: int | None = None
    for _ in range(MAX_ELEMENTS):
        header = cursor.read_exact(8)
        if header is None:
            break
        chunk_id, size = struct.unpack("<4sI", header)
        if chunk_id == b"fmt ":
            body = cursor.read_exact(min(size, _WAV_FMT_EXTENSIBLE_BYTES))
            if body is None or len(body) < 16:
                return None
            tag, channels, rate, byte_rate, _align = struct.unpack("<HHIIH", body[:14])
            bits = struct.unpack("<H", body[14:16])[0]
            if tag == _WAVE_FORMAT_EXTENSIBLE and len(body) >= 26:
                tag = struct.unpack_from("<H", body, 24)[0]
            fmt = (tag, channels, rate, byte_rate, bits)
            if not cursor.skip(size - len(body) + (size & 1)):
                break
        elif chunk_id == b"data":
            data_bytes = size
            break  # samples follow; nothing after them is needed
        elif not cursor.skip(size + (size & 1)):
            break
    if fmt is None:
        return None
    tag, channels, rate, byte_rate, bits = fmt
    # 0x0001 PCM, 0x0003 IEEE float; anything else is named by its numeric
    # tag rather than guessed at (0x0055 is MP3-in-RIFF, 0x0011 IMA ADPCM...).
    codec = {1: "pcm", 3: "pcm_float"}.get(tag, f"wav_format_{tag}")
    duration = None
    if data_bytes is not None and byte_rate > 0:
        duration = data_bytes / byte_rate
    return AudioInfo(
        codec=codec,
        sample_rate=rate or None,
        channels=channels or None,
        bit_depth=bits or None,
        duration_seconds=duration,
    )


# --- FLAC -------------------------------------------------------------------
#
# `fLaC` then metadata blocks. STREAMINFO (type 0) is mandatory and first; its
# last 8 bytes pack sample rate (20 bits), channels - 1 (3), bits per sample
# - 1 (5) and total samples (36).


_FLAC_STREAMINFO_BYTES = 34


def _read_flac(head: bytes, cursor: _Cursor) -> AudioInfo | None:
    # The magic sniff in `probe_audio` already consumed 12 bytes: the 4-byte
    # `fLaC`, the 4-byte block header, and the first 4 bytes of STREAMINFO.
    if len(head) < 12:
        return None
    block_type = head[4] & 0x7F
    length = int.from_bytes(head[5:8], "big")
    if block_type != 0 or length < _FLAC_STREAMINFO_BYTES:
        return None
    tail = cursor.read_exact(_FLAC_STREAMINFO_BYTES - 4)
    if tail is None:
        return None
    body = head[8:12] + tail
    packed = int.from_bytes(body[10:18], "big")
    rate = packed >> 44
    channels = ((packed >> 41) & 0b111) + 1
    bit_depth = ((packed >> 36) & 0b11111) + 1
    total_samples = packed & 0xF_FFFF_FFFF
    return AudioInfo(
        codec="flac",
        sample_rate=rate or None,
        channels=channels,
        bit_depth=bit_depth,
        duration_seconds=(total_samples / rate) if rate and total_samples else None,
    )


# --- MP3 --------------------------------------------------------------------
#
# Skip any ID3v2 tag, find the first frame sync, and read sample rate and
# channel mode out of the 4-byte frame header. Duration comes from the
# Xing (VBR) or Info (CBR) tag's frame count in that first frame, minus the
# LAME tag's encoder delay and padding — which reproduces ffprobe's answer
# exactly. Without a Xing/Info tag the frames are counted one header at a
# time, flagged inexact only because the encoder delay can't be subtracted.

_MPEG_VERSIONS = {0b11: "MPEG1", 0b10: "MPEG2", 0b00: "MPEG2.5"}
_SAMPLE_RATES = {
    "MPEG1": (44100, 48000, 32000),
    "MPEG2": (22050, 24000, 16000),
    "MPEG2.5": (11025, 12000, 8000),
}
_SAMPLES_PER_FRAME = {
    ("MPEG1", 1): 384, ("MPEG1", 2): 1152, ("MPEG1", 3): 1152,
    ("MPEG2", 1): 384, ("MPEG2", 2): 1152, ("MPEG2", 3): 576,
    ("MPEG2.5", 1): 384, ("MPEG2.5", 2): 1152, ("MPEG2.5", 3): 576,
}
_BITRATES = {
    ("MPEG1", 1): (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    ("MPEG1", 2): (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    ("MPEG1", 3): (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
    ("MPEG2", 1): (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    ("MPEG2", 2): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    ("MPEG2", 3): (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}
# How far past the frame sync a Xing/Info tag can sit: the side-info block is
# at most 32 bytes, plus a 2-byte CRC. Searching a small window is sturdier
# than computing the exact offset from the channel mode.
_XING_SEARCH_BYTES = 200
# The ID3v2 size field is seven bits per byte so a sync pattern cannot appear
# inside it; this caps how far a missing sync is hunted.
_SYNC_SEARCH_BYTES = 64 * 1024


def _read_mp3(head: bytes, cursor: _Cursor) -> AudioInfo | None:
    if head[:3] == b"ID3":
        if len(head) < 10:
            return None
        tag_size = 0
        for byte in head[6:10]:
            tag_size = (tag_size << 7) | (byte & 0x7F)
        if head[5] & 0x10:  # footer present
            tag_size += 10
        if not cursor.skip(10 + tag_size - len(head)):
            return None
        window = cursor.read(_SYNC_SEARCH_BYTES)
    else:
        window = head + cursor.read(_SYNC_SEARCH_BYTES)

    start = -1
    for i in range(len(window) - 3):
        if window[i] == 0xFF and (window[i + 1] & 0xE0) == 0xE0:
            start = i
            break
    if start < 0:
        return None

    frame = window[start:]
    bits = int.from_bytes(frame[:4], "big")
    version = _MPEG_VERSIONS.get((bits >> 19) & 0b11)
    layer_bits = (bits >> 17) & 0b11
    if version is None or layer_bits == 0:
        return None
    layer = 4 - layer_bits
    rate_index = (bits >> 10) & 0b11
    if rate_index == 0b11:
        return None
    sample_rate = _SAMPLE_RATES[version][rate_index]
    channels = 1 if ((bits >> 6) & 0b11) == 0b11 else 2
    per_frame = _SAMPLES_PER_FRAME[(version, layer)]
    bitrate_index = (bits >> 12) & 0xF
    table = _BITRATES.get((version, layer)) or _BITRATES[("MPEG2", 3)]
    bitrate_kbps = table[bitrate_index] if bitrate_index < len(table) else 0

    duration, exact = _mp3_duration(frame, sample_rate, per_frame)
    if duration is None and bitrate_kbps:
        # No Xing/Info tag: count the frames instead. Each header states its
        # own bitrate and so its own length, so this is exact for VBR too —
        # dividing the byte length by the *first* frame's bitrate, which this
        # replaced, read a 1.07 s VBR file as 0.14 s. The count includes the
        # encoder delay and padding a LAME tag would have let us subtract
        # (a frame or two, tens of milliseconds), hence `exact=False`.
        frames = _count_mp3_frames(frame, cursor, version, layer, sample_rate)
        if frames:
            duration, exact = frames * per_frame / sample_rate, False
    return AudioInfo(
        codec="mp3",
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=None,  # lossy: there is no stored sample width
        duration_seconds=duration,
        duration_exact=exact,
    )


def _mp3_duration(
    frame: bytes, sample_rate: int, per_frame: int
) -> tuple[float | None, bool]:
    region = frame[:_XING_SEARCH_BYTES]
    for tag in (b"Xing", b"Info"):
        index = region.find(tag)
        if index < 0:
            continue
        if len(frame) < index + 8:
            return None, True
        flags = struct.unpack_from(">I", frame, index + 4)[0]
        offset = index + 8
        if not flags & 0x1:
            return None, True  # no frame count: nothing to compute from
        if len(frame) < offset + 4:
            return None, True
        frames = struct.unpack_from(">I", frame, offset)[0]
        offset += 4
        offset += 4 if flags & 0x2 else 0  # byte count
        offset += 100 if flags & 0x4 else 0  # seek table
        offset += 4 if flags & 0x8 else 0  # quality indicator
        samples = frames * per_frame
        # LAME-style tag: a 9-byte encoder string, then fixed fields, with
        # encoder delay (12 bits) and end padding (12 bits) at offset 21.
        # Subtracting them is what makes this agree with ffprobe exactly.
        if len(frame) >= offset + 24:
            delay_padding = int.from_bytes(frame[offset + 21 : offset + 24], "big")
            delay = delay_padding >> 12
            padding = delay_padding & 0xFFF
            if 0 <= delay + padding < samples:
                samples -= delay + padding
        return (samples / sample_rate if sample_rate else None), True
    return None, True


# ~15 hours of 44.1 kHz audio; past this the walk gives up rather than spin.
_MAX_MP3_FRAMES = 2_000_000
_MP3_READ_CHUNK = 64 * 1024


def _mp3_frame_length(bits: int, version: str, layer: int, sample_rate: int) -> int | None:
    table = _BITRATES.get((version, layer)) or _BITRATES[("MPEG2", 3)]
    bitrate_index = (bits >> 12) & 0xF
    if bitrate_index in (0, 0xF):  # free-format or invalid: length unknowable
        return None
    bitrate = table[bitrate_index] * 1000
    padding = (bits >> 9) & 0x1
    if layer == 1:
        return (12 * bitrate // sample_rate + padding) * 4
    if layer == 3 and version != "MPEG1":
        return 72 * bitrate // sample_rate + padding
    return 144 * bitrate // sample_rate + padding


def _count_mp3_frames(
    first: bytes, cursor: _Cursor, version: str, layer: int, sample_rate: int
) -> int | None:
    """Walk frame headers from the first sync to the end of the stream.

    A header only counts if it repeats the first frame's version, layer and
    sample rate — a stray 0xFFE sync inside frame data, or the ID3v1 `TAG`
    trailer, ends the walk instead of being miscounted.
    """
    buffer = first
    position = 0
    frames = 0
    while frames < _MAX_MP3_FRAMES:
        while len(buffer) - position < 4:
            chunk = cursor.read(_MP3_READ_CHUNK)
            if not chunk:
                return frames
            buffer = buffer[position:] + chunk
            position = 0
        bits = int.from_bytes(buffer[position : position + 4], "big")
        if (bits >> 21) != 0x7FF:
            return frames
        if (
            _MPEG_VERSIONS.get((bits >> 19) & 0b11) != version
            or 4 - ((bits >> 17) & 0b11) != layer
            or ((bits >> 10) & 0b11) == 0b11
            or _SAMPLE_RATES[version][(bits >> 10) & 0b11] != sample_rate
        ):
            return frames
        length = _mp3_frame_length(bits, version, layer, sample_rate)
        if length is None or length < 4:
            return frames
        frames += 1
        position += length
        if position > len(buffer):
            # The frame runs past what is buffered: step over the rest.
            if not cursor.skip(position - len(buffer)):
                return frames
            buffer, position = b"", 0
    return None


# --- MP4 / MOV / M4V (ISO base media file format) ---------------------------
#
# A tree of size+fourcc boxes. The fields wanted are:
#   moov/mvhd                  overall timescale and duration
#   moov/trak/tkhd             display width/height (16.16 fixed point)
#   moov/trak/mdia/hdlr        which track is the video one ('vide')
#   moov/trak/mdia/mdhd        that track's own timescale and duration
#   moov/trak/mdia/minf/stbl/
#     stsd                     codec fourcc ('avc1', 'hvc1', ...)
#     stsz                     sample count, i.e. the frame count
# `moov` follows `mdat` unless the file was written "faststart", so the walk
# steps over the payload to reach it.

_ISOBMFF_CODECS = {
    "avc1": "h264", "avc3": "h264", "hev1": "hevc", "hvc1": "hevc",
    "av01": "av1", "vp09": "vp9", "mp4v": "mpeg4",
}


def _read_isobmff(head: bytes, cursor: _Cursor) -> VideoInfo | None:
    ftyp_size = struct.unpack_from(">I", head, 0)[0]
    if ftyp_size < len(head) or not cursor.skip(ftyp_size - len(head)):
        return None
    for _ in range(MAX_ELEMENTS):
        box = _next_box(cursor)
        if box is None:
            return None
        box_type, payload_size = box
        if box_type == b"moov":
            body = cursor.read_exact(payload_size)
            return _parse_moov(body) if body is not None else None
        if not cursor.skip(payload_size):
            return None
    return None


def _next_box(cursor: _Cursor) -> tuple[bytes, int] | None:
    """One box header, returning its type and remaining payload length."""
    header = cursor.read_exact(8)
    if header is None:
        return None
    size, box_type = struct.unpack(">I4s", header)
    consumed = 8
    if size == 1:  # 64-bit extended size
        extended = cursor.read_exact(8)
        if extended is None:
            return None
        size = struct.unpack(">Q", extended)[0]
        consumed = 16
    elif size == 0:  # runs to end of file
        return box_type, MAX_SKIP_BYTES
    if size < consumed:
        return None
    return box_type, size - consumed


def _iter_boxes(body: bytes) -> list[tuple[bytes, bytes]]:
    """Split one box's payload into its child boxes, in order."""
    children: list[tuple[bytes, bytes]] = []
    offset = 0
    while offset + 8 <= len(body) and len(children) < MAX_ELEMENTS:
        size, box_type = struct.unpack_from(">I4s", body, offset)
        start = offset + 8
        if size == 1:
            if offset + 16 > len(body):
                break
            size = struct.unpack_from(">Q", body, offset + 8)[0]
            start = offset + 16
        elif size == 0:
            size = len(body) - offset
        if size < start - offset:
            break
        end = min(offset + size, len(body))
        children.append((box_type, body[start:end]))
        offset += size
    return children


def _find_box(body: bytes, box_type: bytes) -> bytes | None:
    for child_type, child in _iter_boxes(body):
        if child_type == box_type:
            return child
    return None


def _timescale_duration(body: bytes, version_1_offset: int) -> tuple[int, int] | None:
    """mvhd/mdhd share a layout that differs only in field widths by version."""
    if not body:
        return None
    if body[0] == 1:
        if len(body) < version_1_offset + 12:
            return None
        timescale, duration = struct.unpack_from(">IQ", body, version_1_offset)
    else:
        offset = version_1_offset - 8
        if len(body) < offset + 8:
            return None
        timescale, duration = struct.unpack_from(">II", body, offset)
    return (timescale, duration) if timescale else None


def _parse_moov(body: bytes) -> VideoInfo | None:
    duration: float | None = None
    mvhd = _find_box(body, b"mvhd")
    if mvhd is not None:
        pair = _timescale_duration(mvhd, 20)
        if pair is not None:
            duration = pair[1] / pair[0]

    for box_type, trak in _iter_boxes(body):
        if box_type != b"trak":
            continue
        mdia = _find_box(trak, b"mdia")
        if mdia is None:
            continue
        hdlr = _find_box(mdia, b"hdlr")
        # Only the video track; `minf` holds a second hdlr (a data handler,
        # 'url ' in QuickTime files) so this must read mdia's direct child.
        if hdlr is None or len(hdlr) < 12 or hdlr[8:12] != b"vide":
            continue
        info = _parse_video_trak(trak, mdia)
        return VideoInfo(
            codec=info.codec,
            width=info.width,
            height=info.height,
            duration_seconds=info.duration_seconds or duration,
            frame_rate=info.frame_rate,
            frame_count=info.frame_count,
        )
    return VideoInfo(duration_seconds=duration) if duration is not None else None


def _parse_video_trak(trak: bytes, mdia: bytes) -> VideoInfo:
    width = height = None
    tkhd = _find_box(trak, b"tkhd")
    if tkhd is not None:
        # Width/height are 16.16 fixed point in the last 8 bytes of tkhd.
        offset = 84 if tkhd[:1] == b"\x01" else 76
        if len(tkhd) >= offset + 8:
            raw_w, raw_h = struct.unpack_from(">II", tkhd, offset)
            width = round(raw_w / 65536) or None
            height = round(raw_h / 65536) or None

    track_duration: float | None = None
    mdhd = _find_box(mdia, b"mdhd")
    if mdhd is not None:
        pair = _timescale_duration(mdhd, 20)
        if pair is not None:
            track_duration = pair[1] / pair[0]

    codec: str | None = None
    frame_count: int | None = None
    minf = _find_box(mdia, b"minf")
    stbl = _find_box(minf, b"stbl") if minf is not None else None
    if stbl is not None:
        stsd = _find_box(stbl, b"stsd")
        if stsd is not None and len(stsd) >= 16:
            fourcc = stsd[12:16].decode("latin1")
            codec = _ISOBMFF_CODECS.get(fourcc, fourcc)
        stsz = _find_box(stbl, b"stsz")
        if stsz is not None and len(stsz) >= 12:
            frame_count = struct.unpack_from(">I", stsz, 8)[0]

    frame_rate = None
    if frame_count and track_duration:
        frame_rate = round(frame_count / track_duration, 3)
    return VideoInfo(
        codec=codec,
        width=width,
        height=height,
        duration_seconds=track_duration,
        frame_rate=frame_rate,
        frame_count=frame_count,
    )


# --- WebM / Matroska (EBML) -------------------------------------------------
#
# Nested elements, each a variable-length id then a variable-length size.
# Wanted: Segment/Info's TimecodeScale (nanoseconds per tick, default 1e6) and
# Duration (a float in ticks), and the video TrackEntry's PixelWidth,
# PixelHeight, CodecID and DefaultDuration (nanoseconds per frame).
# Clusters hold the frames and are skipped.

_EBML_SEGMENT = 0x18538067
_EBML_INFO = 0x1549A966
_EBML_TIMECODE_SCALE = 0x2AD7B1
_EBML_DURATION = 0x4489
_EBML_TRACKS = 0x1654AE6B
_EBML_TRACK_ENTRY = 0xAE
_EBML_TRACK_TYPE = 0x83
_EBML_CODEC_ID = 0x86
_EBML_DEFAULT_DURATION = 0x23E383
_EBML_VIDEO = 0xE0
_EBML_PIXEL_WIDTH = 0xB0
_EBML_PIXEL_HEIGHT = 0xBA
_EBML_TRACK_TYPE_VIDEO = 1
# Matroska spells codecs 'V_VP9', 'V_MPEG4/ISO/AVC'; map the common ones onto
# the same names the ISO-BMFF side reports so a mixed archive reads uniformly.
_MATROSKA_CODECS = {
    "V_VP8": "vp8", "V_VP9": "vp9", "V_AV1": "av1",
    "V_MPEG4/ISO/AVC": "h264", "V_MPEGH/ISO/HEVC": "hevc",
}
# Elements beyond this size are payload (a Cluster), never metadata.
_EBML_MAX_PARSED_ELEMENT = 4 * 1024 * 1024


def _read_matroska(head: bytes, cursor: _Cursor) -> VideoInfo | None:
    # The EBML header's own size is a vint right after the 4-byte magic.
    size, consumed = _read_vint(head, 4, keep_marker=False)
    if size is None:
        return None
    if not cursor.skip(4 + consumed + size - len(head)):
        return None
    for _ in range(MAX_ELEMENTS):
        element = _next_ebml(cursor)
        if element is None:
            return None
        element_id, payload_size = element
        if element_id == _EBML_SEGMENT:
            return _parse_segment(cursor, payload_size)
        if not cursor.skip(payload_size):
            return None
    return None


def _read_vint(
    data: bytes, offset: int, *, keep_marker: bool
) -> tuple[int | None, int]:
    """One EBML variable-length integer. Ids keep their marker bit (that is
    what makes them distinct constants); sizes have it stripped."""
    if offset >= len(data):
        return None, 0
    first = data[offset]
    if first == 0:
        return None, 0  # a 9+ byte vint: not something this reads
    length = 8 - first.bit_length() + 1
    if offset + length > len(data):
        return None, 0
    value = first if keep_marker else first & ((1 << (8 - length)) - 1)
    for i in range(1, length):
        value = (value << 8) | data[offset + i]
    return value, length


def _next_ebml(cursor: _Cursor) -> tuple[int, int] | None:
    """Read one element's id and payload size off the stream."""
    header = b""
    for _ in range(16):  # id and size are at most 4 + 8 bytes
        byte = cursor.read(1)
        if not byte:
            return None
        header += byte
        element_id, id_length = _read_vint(header, 0, keep_marker=True)
        if element_id is None:
            continue
        size, size_length = _read_vint(header, id_length, keep_marker=False)
        if size is None:
            continue
        if id_length + size_length == len(header):
            return element_id, size
    return None


def _parse_segment(cursor: _Cursor, segment_size: int) -> VideoInfo | None:
    timecode_scale = 1_000_000  # nanoseconds per tick, the spec's default
    ticks: float | None = None
    video: dict[str, Any] = {}
    consumed = 0
    for _ in range(MAX_ELEMENTS):
        if consumed >= segment_size:
            break
        before = cursor.offset
        element = _next_ebml(cursor)
        if element is None:
            break
        element_id, payload_size = element
        consumed += cursor.offset - before + payload_size
        if element_id in (_EBML_INFO, _EBML_TRACKS):
            if payload_size > _EBML_MAX_PARSED_ELEMENT:
                return None
            body = cursor.read_exact(payload_size)
            if body is None:
                break
            if element_id == _EBML_INFO:
                scale, duration = _parse_ebml_info(body)
                timecode_scale = scale or timecode_scale
                ticks = duration
            else:
                video = _parse_ebml_tracks(body)
            if ticks is not None and video:
                break  # both halves in hand; the clusters hold nothing else
        elif not cursor.skip(payload_size):
            break

    duration = ticks * timecode_scale / 1e9 if ticks is not None else None
    frame_nanos = video.get("default_duration")
    frame_rate = round(1e9 / frame_nanos, 3) if frame_nanos else None
    if duration is None and not video:
        return None
    return VideoInfo(
        codec=video.get("codec"),
        width=video.get("width"),
        height=video.get("height"),
        duration_seconds=duration,
        frame_rate=frame_rate,
        # Matroska stores no frame count; deriving one from duration x rate
        # would be a guess dressed up as a fact, so it stays unknown.
        frame_count=None,
    )


def _iter_ebml(body: bytes) -> list[tuple[int, bytes]]:
    children: list[tuple[int, bytes]] = []
    offset = 0
    while offset < len(body) and len(children) < MAX_ELEMENTS:
        element_id, id_length = _read_vint(body, offset, keep_marker=True)
        if element_id is None:
            break
        size, size_length = _read_vint(body, offset + id_length, keep_marker=False)
        if size is None:
            break
        start = offset + id_length + size_length
        children.append((element_id, body[start : start + size]))
        offset = start + size
    return children


def _parse_ebml_info(body: bytes) -> tuple[int | None, float | None]:
    scale: int | None = None
    duration: float | None = None
    for element_id, payload in _iter_ebml(body):
        if element_id == _EBML_TIMECODE_SCALE:
            scale = int.from_bytes(payload, "big") or None
        elif element_id == _EBML_DURATION:
            if len(payload) == 4:
                duration = struct.unpack(">f", payload)[0]
            elif len(payload) == 8:
                duration = struct.unpack(">d", payload)[0]
    return scale, duration


def _parse_ebml_tracks(body: bytes) -> dict[str, Any]:
    for element_id, entry in _iter_ebml(body):
        if element_id != _EBML_TRACK_ENTRY:
            continue
        track: dict[str, Any] = {}
        is_video = False
        for child_id, payload in _iter_ebml(entry):
            if child_id == _EBML_TRACK_TYPE:
                is_video = int.from_bytes(payload, "big") == _EBML_TRACK_TYPE_VIDEO
            elif child_id == _EBML_CODEC_ID:
                name = payload.rstrip(b"\x00").decode("latin1")
                track["codec"] = _MATROSKA_CODECS.get(name, name)
            elif child_id == _EBML_DEFAULT_DURATION:
                track["default_duration"] = int.from_bytes(payload, "big")
            elif child_id == _EBML_VIDEO:
                for video_id, value in _iter_ebml(payload):
                    if video_id == _EBML_PIXEL_WIDTH:
                        track["width"] = int.from_bytes(value, "big") or None
                    elif video_id == _EBML_PIXEL_HEIGHT:
                        track["height"] = int.from_bytes(value, "big") or None
        if is_video:
            return track
    return {}
