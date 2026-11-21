import type { ErrorEvent } from "@sentry/nextjs";

/** Sentry configuration for the web app (R8.2, NFR-6).
 *
 *  Split out from the `instrumentation*.ts` files because those run their
 *  effects at import and cannot be asserted on — the same reason the API keeps
 *  `_sentry_options` separate from `configure_sentry` (see
 *  `studio_api/observability.py`). This module decides *whether* and *how*
 *  Sentry runs; the instrumentation files only act on the answer.
 *
 *  No DSN means no client, matching the API's degrade mode: a deployment that
 *  configures nothing sends nothing anywhere and pays nothing. */

export type SentryInitOptions = {
  dsn: string;
  environment: string;
  release: string | undefined;
  tracesSampleRate: number;
  sendDefaultPii: false;
  /** Scrubs anything credential-bearing before an event leaves the browser. */
  beforeSend: (event: SentryEventLike) => SentryEventLike;
};

/** The SDK's own event type, imported as a type only.
 *
 *  An earlier version of this module declared its own structural shape to stay
 *  independent of the SDK, but that shape was not assignable to what
 *  `Sentry.init` accepts (`ErrorEvent` has no index signature), so the compiler
 *  could not check that the scrubber is a valid `beforeSend` — which is the one
 *  thing worth having checked here. Types are erased at runtime, so the tests
 *  still construct plain objects. */
export type SentryEventLike = ErrorEvent;

/** Request headers an error report may carry off the browser.
 *
 *  An allow-list, for the reason the API's own scrubber gives: a deny-list by
 *  name misses the header nobody thought of. The web app holds a JWT and sends
 *  it as `authorization` on every API call, so this is not hypothetical. */
const SAFE_HEADERS = new Set([
  "accept",
  "accept-encoding",
  "accept-language",
  "content-length",
  "content-type",
  "referer",
  "user-agent",
]);

/** Query parameters that carry a credential in this app's own URLs. */
const SECRET_QUERY_KEYS = ["code", "state", "token", "ticket"];

/** Drops credential-bearing parts of an event's request.
 *
 *  Exported for its own tests. The URL keeps its path but loses any secret
 *  query value, because the path is most of the diagnostic value ("which page
 *  broke?") while `?code=` on the OAuth callback and `?token=` on an invite
 *  link are pure liability. */
export function scrubSentryEvent(event: SentryEventLike): SentryEventLike {
  const request = event.request;
  if (!request) return event;

  if (request.headers) {
    const kept: Record<string, string> = {};
    for (const [name, value] of Object.entries(request.headers)) {
      if (SAFE_HEADERS.has(name.toLowerCase())) kept[name] = value;
    }
    request.headers = kept;
  }
  if (request.url) request.url = redactUrlSecrets(request.url);
  delete request.cookies;
  delete request.data;
  delete request.query_string;
  return event;
}

/** Replaces the value of any secret-bearing query parameter with "[redacted]",
 *  leaving the rest of the URL readable. */
export function redactUrlSecrets(url: string): string {
  const queryStart = url.indexOf("?");
  if (queryStart === -1) return url;
  const path = url.slice(0, queryStart);
  const params = url.slice(queryStart + 1).split("&");
  const cleaned = params.map((pair) => {
    const eq = pair.indexOf("=");
    const key = eq === -1 ? pair : pair.slice(0, eq);
    if (!SECRET_QUERY_KEYS.includes(key.toLowerCase())) return pair;
    return `${key}=[redacted]`;
  });
  return `${path}?${cleaned.join("&")}`;
}

/** Init options, or null when Sentry should not run at all.
 *
 *  `tracesSampleRate` is 0 deliberately: errors are Sentry's job here and
 *  traces are OpenTelemetry's, the same split the API makes. Sampling the same
 *  navigations into two backends buys two half-pictures. */
export function sentryOptions(
  dsn: string | undefined,
  environment: string | undefined,
  release?: string,
): SentryInitOptions | null {
  if (!dsn) return null;
  return {
    dsn,
    environment: environment || "development",
    release,
    tracesSampleRate: 0,
    sendDefaultPii: false,
    beforeSend: scrubSentryEvent,
  };
}
