"use client";

/** Minimal shared primitives (design tokens from docs/07-ui-ux-spec.md §2). */

import { forwardRef } from "react";

export const Button = forwardRef<
  HTMLButtonElement,
  React.ButtonHTMLAttributes<HTMLButtonElement> & {
    variant?: "primary" | "ghost" | "danger";
  }
>(function Button({ variant = "primary", className = "", ...props }, ref) {
  const styles = {
    primary:
      "bg-primary text-white hover:bg-primary/85 disabled:opacity-50 shadow-[0_0_20px_-6px] shadow-primary/50",
    ghost:
      "bg-transparent text-fg-secondary border border-white/10 hover:bg-white/5 hover:text-fg",
    danger: "bg-danger/15 text-danger border border-danger/30 hover:bg-danger/25",
  }[variant];
  return (
    <button
      ref={ref}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-colors disabled:cursor-not-allowed ${styles} ${className}`}
      {...props}
    />
  );
});

export const Input = forwardRef<
  HTMLInputElement,
  React.InputHTMLAttributes<HTMLInputElement>
>(function Input({ className = "", ...props }, ref) {
  return (
    <input
      ref={ref}
      className={`w-full rounded-lg border border-white/10 bg-elevated px-3.5 py-2.5 text-sm text-fg placeholder:text-fg-muted focus:border-primary/60 focus:outline-none focus:ring-2 focus:ring-primary/25 ${className}`}
      {...props}
    />
  );
});

export function Card({
  className = "",
  ...props
}: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={`rounded-xl border border-white/8 bg-surface ${className}`}
      {...props}
    />
  );
}

/** Semantic color tone shared by Badge and the per-page status→tone maps. */
export type Tone = "default" | "primary" | "success" | "warning" | "danger";

export function Badge({
  children,
  tone = "default",
}: {
  children: React.ReactNode;
  tone?: Tone;
}) {
  const tones = {
    default: "bg-white/8 text-fg-secondary",
    primary: "bg-primary/15 text-primary",
    success: "bg-success/15 text-success",
    warning: "bg-warning/15 text-warning",
    danger: "bg-danger/15 text-danger",
  }[tone];
  return (
    <span
      className={`inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ${tones}`}
    >
      {children}
    </span>
  );
}

/** `role="alert"` (NFR-5) makes every form error in the app announce itself the
 * moment it appears — implies `aria-live="assertive"` and `aria-atomic`, so no
 * caller needs its own live region for validation/mutation errors. */
export function ErrorText({ children }: { children: React.ReactNode }) {
  if (!children) return null;
  return (
    <p role="alert" className="text-sm text-danger">
      {children}
    </p>
  );
}
