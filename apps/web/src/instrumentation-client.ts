/** Client-side Sentry (R8.2). A Next 16 file convention: this module's effects
 *  run before the app becomes interactive, with no export required.
 *
 *  Inert without `NEXT_PUBLIC_SENTRY_DSN` — `sentryOptions` returns null and
 *  nothing is initialised, so a deployment that configures nothing ships no
 *  client and dials nowhere. The DSN must be `NEXT_PUBLIC_` to exist in the
 *  browser bundle at all; that is fine, since a DSN is an ingest key, not a
 *  secret (it only permits *sending* events to the project). */

import * as Sentry from "@sentry/nextjs";

import { sentryOptions } from "@/lib/sentry-options";

const options = sentryOptions(
  process.env.NEXT_PUBLIC_SENTRY_DSN,
  process.env.NEXT_PUBLIC_STUDIO_ENV,
  process.env.NEXT_PUBLIC_SENTRY_RELEASE,
);

if (options) {
  // Wrapped: a failure here must never be what stops the app becoming
  // interactive, which is the whole point of instrumenting out-of-band.
  try {
    Sentry.init(options);
  } catch {
    // Nothing to report it to — Sentry is what failed.
  }
}

/** Lets Sentry tie an error to the navigation that caused it. Exported even
 *  when Sentry is off: it is a no-op without an initialised client, and Next
 *  reads this export at build time rather than conditionally. */
export const onRouterTransitionStart = Sentry.captureRouterTransitionStart;
