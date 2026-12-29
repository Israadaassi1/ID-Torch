/** Waveform chart helpers (R4.5) for the `waveform` chart type that
 * studio_api/datasets/profilers.py::waveform_chart stores: per clip, a
 * min/max envelope in [-1, 1] of full scale. Pure, so the drawing and the
 * spoken description are testable without a DOM. */

import { formatDuration } from "@/lib/dataset-summary";

export type WaveformClip = {
  name: string;
  label: string;
  peaks: [number, number][];
  sample_rate: number;
  duration_seconds: number;
  truncated: boolean;
};

/** Buckets at or above this |amplitude| count as hitting full scale. */
export const CLIP_THRESHOLD = 0.99;
/** Peak level below which a clip reads as silent. */
export const SILENCE_DBFS = -60;

const clamp = (v: number) => Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));

/** One vertical stroke per bucket, from its min to its max, with +1 at the
 * top. A flat bucket still gets a 1px stroke so silence isn't invisible. */
export function waveformPath(peaks: [number, number][], width: number, height: number): string {
  if (peaks.length === 0) return "";
  const step = width / peaks.length;
  const y = (v: number) => ((1 - clamp(v)) * height) / 2;
  return peaks
    .map(([lo, hi], i) => {
      const x = (i + 0.5) * step;
      let top = y(Math.max(lo, hi));
      let bottom = y(Math.min(lo, hi));
      if (bottom - top < 1) {
        const mid = (top + bottom) / 2;
        top = mid - 0.5;
        bottom = mid + 0.5;
      }
      return `M${x.toFixed(2)} ${top.toFixed(2)}V${bottom.toFixed(2)}`;
    })
    .join("");
}

/** Peak level in dBFS (0 = full scale), or null for a clip of pure zeros. */
export function peakDbfs(peaks: [number, number][]): number | null {
  const peak = peaks.reduce((m, [lo, hi]) => Math.max(m, Math.abs(clamp(lo)), Math.abs(clamp(hi))), 0);
  return peak > 0 ? 20 * Math.log10(peak) : null;
}

/** Share of buckets that touch full scale — a cheap clipping signal. */
export function clippingFraction(peaks: [number, number][]): number {
  if (peaks.length === 0) return 0;
  const hits = peaks.filter(([lo, hi]) => Math.max(Math.abs(lo), Math.abs(hi)) >= CLIP_THRESHOLD).length;
  return hits / peaks.length;
}

/** What a screen reader hears in place of the picture, and what a sighted
 * user reads under it: the same facts the shape shows. */
export function describeWaveform(clip: WaveformClip): string {
  const parts = [`${formatDuration(clip.duration_seconds)} at ${clip.sample_rate.toLocaleString("en-US")} Hz`];
  const db = peakDbfs(clip.peaks);
  if (db === null || db < SILENCE_DBFS) {
    parts.push("silent");
  } else {
    parts.push(`peak ${db > -0.05 ? "0.0" : db.toFixed(1).replace("-", "−")} dBFS`);
    const clipped = clippingFraction(clip.peaks);
    if (clipped > 0) parts.push(`clipping in ${Math.max(1, Math.round(clipped * 100))}% of the clip`);
  }
  if (clip.truncated) parts.push("first 30 s shown");
  return parts.join(", ");
}
