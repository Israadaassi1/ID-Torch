/** Server-side Sentry for the Next server (R8.2).
 *
 *  `register` runs once per server instance before it serves requests, and
 *  `onRequestError` is how Next hands server-render errors to an observability
 *  provider — without it, an error thrown in a Server Component is logged by
 *  Next and reported nowhere.
 *
 *  Reads `SENTRY_DSN` first so an operator can point the server somewhere
 *  different from the browser (a separate project, or server-only reporting),
 *  falling back to the public DSN so configuring one variable is enough. */

import * as Sentry from "@sentry/nextjs";

import { sentryOptions } from "@/lib/sentry-options";

export function register(): void {
  const options = sentryOptions(
    process.env.SENTRY_DSN || process.env.NEXT_PUBLIC_SENTRY_DSN,
    process.env.STUDIO_ENV || process.env.NEXT_PUBLIC_STUDIO_ENV,
    process.env.NEXT_PUBLIC_SENTRY_RELEASE,
  );
  if (!options) return;
  try {
    Sentry.init(options);
  } catch {
    // Server start must not depend on the error reporter starting.
  }
}

export const onRequestError = Sentry.captureRequestError;
