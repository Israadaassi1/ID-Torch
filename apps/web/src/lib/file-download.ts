/** Downloading an authenticated server file (self-host bundles, FR-13.6;
 * checkpoint downloads) that redirects to presigned, cross-origin storage.
 *
 * A plain `<a href>` can't carry the app's bearer token for the first hop
 * to our own API, and the typed `api` client would try to JSON-parse a
 * binary body — so this does a raw authenticated fetch (the browser
 * follows the redirect and drops the Authorization header on that
 * cross-origin hop automatically, which is correct: the presigned URL
 * carries its own signature) and saves the resulting blob via the same
 * temporary-link trick as doc-export.ts's downloadText. */

import { API_URL, useAuth } from "@/lib/auth-store";
import { UnavailableError } from "@/lib/connection";

export async function downloadAuthenticatedFile(path: string, filename: string): Promise<void> {
  const token = await useAuth.getState().ensureFreshToken();
  const res = await fetch(`${API_URL}/api/v1${path}`, {
    headers: token ? { authorization: `Bearer ${token}` } : {},
  }).catch(() => {
    throw new UnavailableError();
  });
  if (!res.ok) {
    throw new Error("Could not download the file. Try again.");
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
