/** Conversation switching for the AI panel (FR-2.1). */

export type ConversationLike = { id: string; title: string; updated_at: string };

/** The server names a fresh conversation this until the first message is sent. */
export const BLANK_TITLE = "New conversation";

/** Use the remembered conversation if it still exists, else the newest one
 * (the API lists newest first). */
export function pickConversation<T extends ConversationLike>(
  list: readonly T[],
  selectedId: string | null,
): T | null {
  return list.find((c) => c.id === selectedId) ?? list[0] ?? null;
}

/** An untouched conversation. Starting "a new chat" from one would only create
 * another empty entry, so the UI keeps the current one instead. */
export const isBlank = (c: Pick<ConversationLike, "title">): boolean => c.title === BLANK_TITLE;

export function conversationLabel(c: Pick<ConversationLike, "title">, max = 42): string {
  const title = c.title.trim() || BLANK_TITLE;
  return title.length <= max ? title : `${title.slice(0, max - 1)}…`;
}

const KEY_PREFIX = "studio-conversation:";

/** Remember the chosen conversation per project for this browser tab. */
export function loadSelectedConversation(projectId: string): string | null {
  try {
    return sessionStorage.getItem(KEY_PREFIX + projectId);
  } catch {
    return null;
  }
}

export function saveSelectedConversation(projectId: string, conversationId: string): void {
  try {
    sessionStorage.setItem(KEY_PREFIX + projectId, conversationId);
  } catch {
    // Storage can be unavailable (private mode); the choice just won't persist.
  }
}
