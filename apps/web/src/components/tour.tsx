"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { clampStepIndex, TOUR_STEPS } from "@/lib/tour";
import { LiveRegion } from "@/components/live-region";

const PAD = 6; // spotlight padding around the target, in px

/** First-run onboarding tour (R8.5): a spotlight + popover walk through the
 * app shell (project switcher, rail, palette, AI panel, learning mode). Global
 * reduced-motion handling lives in globals.css, so this component only needs
 * to position itself correctly — no bespoke animation logic. */
export function Tour({ onDone }: { onDone: () => void }) {
  const [index, setIndex] = useState(0);
  const [rect, setRect] = useState<DOMRect | null>(null);
  const nextRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);

  // Only offer steps whose target actually exists on this page.
  const steps = TOUR_STEPS.filter((s) => document.querySelector(`[data-tour="${s.id}"]`));
  const i = clampStepIndex(index, steps.length);
  const step = steps[i];

  useLayoutEffect(() => {
    if (!step) return;
    const measure = () => {
      const el = document.querySelector(`[data-tour="${step.id}"]`);
      setRect(el?.getBoundingClientRect() ?? null);
    };
    measure();
    window.addEventListener("resize", measure);
    window.addEventListener("scroll", measure, true);
    return () => {
      window.removeEventListener("resize", measure);
      window.removeEventListener("scroll", measure, true);
    };
  }, [step]);

  useEffect(() => {
    nextRef.current?.focus();
  }, [i]);

  if (!step) {
    // Nothing on this page to point at; don't block the user on an empty tour.
    if (steps.length === 0) onDone();
    return null;
  }

  const last = i === steps.length - 1;

  function go(delta: 1 | -1) {
    setIndex((cur) => clampStepIndex(cur + delta, steps.length));
  }

  function onKeyDown(e: React.KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault();
      onDone();
    } else if (e.key === "ArrowRight" || e.key === "Enter") {
      e.preventDefault();
      if (last) onDone();
      else go(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      go(-1);
    } else if (e.key === "Tab") {
      // Keep focus inside the small dialog; it has no other tab stops worth escaping to.
      e.preventDefault();
      const focusables = dialogRef.current?.querySelectorAll<HTMLElement>("button");
      if (!focusables?.length) return;
      const list = Array.from(focusables);
      const at = list.indexOf(document.activeElement as HTMLElement);
      const to = (at + (e.shiftKey ? -1 : 1) + list.length) % list.length;
      list[to]?.focus();
    }
  }

  const spotlight = rect
    ? {
        top: rect.top - PAD,
        left: rect.left - PAD,
        width: rect.width + PAD * 2,
        height: rect.height + PAD * 2,
      }
    : null;

  // Place the popover on the requested side, then clamp it into the viewport.
  const popover = (() => {
    const width = 320;
    const gap = 12;
    if (!rect) return { top: 80, left: 80 };
    // On a phone the rail is a full-width strip: no room beside it, so go below.
    const beside = step.placement === "right" && rect.right + gap + width <= window.innerWidth;
    let top = beside ? rect.top : rect.bottom + gap;
    let left = beside ? rect.right + gap : rect.left;
    if (typeof window !== "undefined") {
      left = Math.min(left, window.innerWidth - width - 16);
      top = Math.min(top, window.innerHeight - 220);
    }
    return { top: Math.max(16, top), left: Math.max(16, left) };
  })();

  return (
    <div className="fixed inset-0 z-50" onKeyDown={onKeyDown}>
      <LiveRegion message={`Step ${i + 1} of ${steps.length}: ${step.title}`} />
      {/* Dims the page while leaving a hole over the target; not a click-catcher
          itself so the highlighted element stays visually reachable, but the
          tour is otherwise keyboard/Skip driven rather than click-through. */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 rounded-lg transition-[top,left,width,height] duration-200"
        style={
          spotlight
            ? {
                top: spotlight.top,
                left: spotlight.left,
                width: spotlight.width,
                height: spotlight.height,
                boxShadow: "0 0 0 9999px rgba(5,6,9,0.72)",
              }
            : { boxShadow: "0 0 0 9999px rgba(5,6,9,0.72)" }
        }
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label="Tour"
        style={{ top: popover.top, left: popover.left, width: 320 }}
        className="fixed rounded-xl border border-white/10 bg-surface/95 p-4 shadow-2xl backdrop-blur-xl"
      >
        <p className="text-[11px] font-medium uppercase tracking-wide text-fg-muted">
          Step {i + 1} of {steps.length}
        </p>
        <h2 className="mt-1 text-sm font-semibold text-fg">{step.title}</h2>
        <p className="mt-1.5 text-sm text-fg-secondary">{step.body}</p>
        <div className="mt-4 flex items-center justify-between">
          <button
            onClick={onDone}
            className="rounded-md px-2 py-1 text-xs text-fg-muted transition-colors hover:bg-white/5 hover:text-fg"
          >
            Skip
          </button>
          <div className="flex items-center gap-2">
            {i > 0 && (
              <button
                onClick={() => go(-1)}
                className="rounded-md px-2.5 py-1 text-xs text-fg-secondary transition-colors hover:bg-white/5 hover:text-fg"
              >
                Back
              </button>
            )}
            <button
              ref={nextRef}
              onClick={() => (last ? onDone() : go(1))}
              className="rounded-md bg-primary/90 px-2.5 py-1 text-xs font-medium text-white transition-colors hover:bg-primary"
            >
              {last ? "Done" : "Next"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
