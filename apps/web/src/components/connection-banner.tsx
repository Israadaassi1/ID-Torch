"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { api } from "@/lib/api/client";
import { useConnection } from "@/lib/connection";

/** Says why nothing is loading, keeps asking the server, and reloads what failed
 * once it answers. */
export function ConnectionBanner() {
  const down = useConnection((s) => s.down);
  const queryClient = useQueryClient();
  const attempts = useRef(0);
  const wasDown = useRef(false);

  useEffect(() => {
    if (!down) {
      if (!wasDown.current) return;
      wasDown.current = false;
      attempts.current = 0;
      void queryClient.invalidateQueries({ predicate: (q) => q.state.status === "error" });
      return;
    }
    wasDown.current = true;
    const backoff = Math.min(30_000, 2_000 * 2 ** attempts.current);
    const timer = setTimeout(
      () => {
        attempts.current += 1;
        const settle = (up: boolean) => {
          // A newer failure has already scheduled its own attempt.
          if (useConnection.getState().down !== down) return;
          // A new object, so that the next attempt gets scheduled.
          useConnection.setState({ down: up ? null : { ...down } });
        };
        // A real request, which also renews the session if it is due.
        api.GET("/api/v1/me").then(
          ({ response }) => settle(response.status < 500),
          () => settle(false),
        );
      },
      Math.max(down.retryAt - Date.now(), backoff),
    );
    return () => clearTimeout(timer);
  }, [down, queryClient]);

  if (!down) return null;
  return (
    <p
      role="alert"
      className="fixed inset-x-0 bottom-3 z-50 mx-auto w-fit max-w-[90vw] rounded-lg border border-danger/30 bg-elevated px-4 py-2 text-sm text-danger shadow-lg"
    >
      {down.reason} Retrying…
    </p>
  );
}
