const KEY = "studio-oauth-client";

/** A secret of this browser, sent along when a sign-in starts and returned with
 * the tokens. Without it, a link to /oauth/callback could sign you in to someone
 * else's account. */
export function oauthClient(): string {
  const saved = localStorage.getItem(KEY);
  if (saved) return saved;
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const made = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  localStorage.setItem(KEY, made);
  return made;
}

export function isOauthClient(returned: string | null): boolean {
  return !!returned && returned === localStorage.getItem(KEY);
}

/** Used once: the next sign-in makes a new one. */
export function forgetOauthClient() {
  localStorage.removeItem(KEY);
}
