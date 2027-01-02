import { useSyncExternalStore } from "react";

import { API_URL } from "@/lib/auth-store";
import { oauthClient } from "@/lib/oauth-client";

const PROVIDERS = [
  ["google", "Google"],
  ["github", "GitHub"],
] as const;

const never = () => () => undefined;

/** Plain links: signing in leaves this site and comes back to /oauth/callback. */
export function OAuthButtons() {
  const client = useSyncExternalStore(never, oauthClient, () => "");
  return (
    <>
      <div className="my-4 flex items-center gap-2 text-xs text-fg-muted">
        <span className="h-px flex-1 bg-white/10" />
        or
        <span className="h-px flex-1 bg-white/10" />
      </div>
      <div className="flex flex-col gap-2">
        {PROVIDERS.map(([id, name]) => (
          <a
            key={id}
            href={`${API_URL}/api/v1/auth/oauth/${id}/login?client=${client}`}
            className="flex items-center justify-center gap-2 rounded-lg border border-white/10 bg-elevated px-4 py-2.5 text-sm text-fg hover:bg-white/5"
          >
            Continue with {name}
          </a>
        ))}
      </div>
    </>
  );
}
