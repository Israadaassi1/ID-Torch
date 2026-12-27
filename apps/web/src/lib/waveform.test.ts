import { describe, expect, it } from "vitest";

import { clippingFraction, describeWaveform, peakDbfs, waveformPath, type WaveformClip } from "./waveform";

const clip = (peaks: [number, number][], extra: Partial<WaveformClip> = {}): WaveformClip => ({
  name: "speech/a.wav",
  label: "speech",
  peaks,
  sample_rate: 16000,
  duration_seconds: 0.5,
  truncated: false,
  ...extra,
});

describe("waveformPath", () => {
  it("draws one stroke per bucket from max (top) to min (bottom)", () => {
    // width 20, height 10: bucket centres at x=5 and x=15; +1 is y=0, -1 is y=10.
    expect(waveformPath([[-1, 1], [-0.5, 0]], 20, 10)).toBe("M5.00 0.00V10.00M15.00 5.00V7.50");
  });

  it("keeps a flat bucket visible as a 1px stroke around its level", () => {
    expect(waveformPath([[0, 0]], 10, 10)).toBe("M5.00 4.50V5.50");
  });

  it("clamps out-of-range and non-finite values instead of drawing off-canvas", () => {
    expect(waveformPath([[-3, 7]], 10, 10)).toBe("M5.00 0.00V10.00");
    expect(waveformPath([[NaN, NaN]], 10, 10)).toBe("M5.00 4.50V5.50");
  });

  it("returns an empty path for no buckets", () => {
    expect(waveformPath([], 100, 10)).toBe("");
  });
});

describe("peakDbfs and clippingFraction", () => {
  it("reads the loudest bucket in dBFS", () => {
    expect(peakDbfs([[-0.5, 0.25]])).toBeCloseTo(-6.02, 2);
    expect(peakDbfs([[-1, 1]])).toBe(0);
    expect(peakDbfs([[0, 0]])).toBeNull();
  });

  it("counts the share of buckets at full scale", () => {
    expect(clippingFraction([[-1, 0.2], [0, 0.3], [-0.2, 0.995], [0, 0]])).toBe(0.5);
    expect(clippingFraction([])).toBe(0);
  });
});

describe("describeWaveform", () => {
  it("states duration, rate and peak level", () => {
    expect(describeWaveform(clip([[-0.5, 0.5]]))).toBe("0.5 s at 16,000 Hz, peak −6.0 dBFS");
  });

  it("calls out clipping and truncation", () => {
    const text = describeWaveform(
      clip([[-1, 1], [-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]], { truncated: true, duration_seconds: 95 }),
    );
    expect(text).toBe("1 min 35 s at 16,000 Hz, peak 0.0 dBFS, clipping in 25% of the clip, first 30 s shown");
  });

  it("calls a near-zero clip silent rather than quoting a meaningless level", () => {
    expect(describeWaveform(clip([[0, 0]]))).toBe("0.5 s at 16,000 Hz, silent");
    expect(describeWaveform(clip([[-0.0001, 0.0001]]))).toBe("0.5 s at 16,000 Hz, silent");
  });
});
