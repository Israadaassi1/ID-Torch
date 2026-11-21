import { describe, expect, it } from "vitest";

import {
  redactUrlSecrets,
  scrubSentryEvent,
  sentryOptions,
  type SentryEventLike,
} from "./sentry-options";

/** An error event. `type: undefined` is the discriminant the SDK's
 *  `ErrorEvent` requires to distinguish it from transaction events. */
const event = (parts: Partial<SentryEventLike>): SentryEventLike =>
  ({ type: undefined, ...parts }) as SentryEventLike;

describe("sentryOptions", () => {
  it("returns null without a DSN, so nothing is initialised", () => {
    expect(sentryOptions(undefined, "production")).toBeNull();
    expect(sentryOptions("", "production")).toBeNull();
  });

  it("does not opt into PII, and leaves tracing to OpenTelemetry", () => {
    const options = sentryOptions("https://k@o1.ingest.sentry.io/1", "production", "web@1.2.3");
    expect(options).not.toBeNull();
    expect(options!.sendDefaultPii).toBe(false);
    // Errors are Sentry's job here; traces are OTel's. Sampling the same
    // navigations into both backends would buy two half-pictures.
    expect(options!.tracesSampleRate).toBe(0);
    expect(options!.environment).toBe("production");
    expect(options!.release).toBe("web@1.2.3");
  });

  it("falls back to a named environment rather than undefined", () => {
    expect(sentryOptions("https://k@o1.ingest.sentry.io/1", undefined)!.environment).toBe(
      "development",
    );
  });

  it("wires the scrubber in as beforeSend", () => {
    const options = sentryOptions("https://k@o1.ingest.sentry.io/1", "production")!;
    const scrubbed = options.beforeSend(event({ request: { cookies: { session: "abc" } } }));
    expect(scrubbed.request?.cookies).toBeUndefined();
  });
});

describe("scrubSentryEvent", () => {
  it("keeps only allow-listed headers", () => {
    // The app sends a JWT as `authorization` on every API call, so this is the
    // realistic case rather than a hypothetical one.
    const raw = event({
      request: {
        headers: {
          "Content-Type": "application/json",
          "User-Agent": "studio-web/1.0",
          Authorization: "Bearer eyJhbGciOi.payload.sig",
          Cookie: "studio_refresh=abc",
          "X-Api-Key": "sk-live-xxx",
          "X-Studio-Internal-Token": "internal-xxx",
        },
      },
    });
    const headers = scrubSentryEvent(raw).request!.headers!;
    expect(Object.keys(headers).sort()).toEqual(["Content-Type", "User-Agent"]);
  });

  it("drops cookies, body and the raw query string", () => {
    const raw = event({
      request: {
        cookies: { studio_refresh: "abc" },
        data: { refresh_token: "rt_xxx" },
        query_string: "code=gho_oauthcode",
      },
    });
    const request = scrubSentryEvent(raw).request!;
    expect(request.cookies).toBeUndefined();
    expect(request.data).toBeUndefined();
    expect(request.query_string).toBeUndefined();
  });

  it("leaves an event with no request alone", () => {
    const raw = event({ message: "boom" });
    expect(scrubSentryEvent(raw)).toEqual({ type: undefined, message: "boom" });
  });
});

describe("redactUrlSecrets", () => {
  it("keeps the path but redacts credential-bearing parameters", () => {
    // Two real URLs in this app: the GitHub OAuth callback and an invite link.
    expect(redactUrlSecrets("https://app/oauth/callback?code=gho_x&state=nonce")).toBe(
      "https://app/oauth/callback?code=[redacted]&state=[redacted]",
    );
    expect(redactUrlSecrets("https://app/invite/accept?token=inv_x&ref=email")).toBe(
      "https://app/invite/accept?token=[redacted]&ref=email",
    );
  });

  it("leaves harmless URLs and parameters untouched", () => {
    expect(redactUrlSecrets("https://app/p/123/train")).toBe("https://app/p/123/train");
    expect(redactUrlSecrets("https://app/p/123/train?run=abc")).toBe(
      "https://app/p/123/train?run=abc",
    );
  });

  it("handles a valueless parameter without inventing one", () => {
    expect(redactUrlSecrets("https://app/x?debug")).toBe("https://app/x?debug");
  });
});
