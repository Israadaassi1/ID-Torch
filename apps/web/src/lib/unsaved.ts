import { useEffect } from "react";

export const DISCARD = "Discard your unsaved changes to this model?";

/** Editors on the page that hold unsaved edits. */
const holders = new Set<symbol>();

/** True when nothing is unsaved, or the user agrees to lose it. Ask before any
 * navigation that is not a link: `router.push`, or switching what is shown. */
export function mayLeave(): boolean {
  return holders.size === 0 || window.confirm(DISCARD);
}

/** The link a plain click would follow in this tab to another address. */
function linkOut(e: MouseEvent): HTMLAnchorElement | null {
  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return null;
  const link = e.target instanceof Element ? e.target.closest<HTMLAnchorElement>("a[href]") : null;
  if (!link || (link.target && link.target !== "_self") || link.hasAttribute("download")) return null;
  const to = new URL(link.href, window.location.href);
  if (!to.protocol.startsWith("http")) return null; // mailto: and blob: leave the page alone
  const { origin, pathname, search } = window.location;
  const samePage = to.origin === origin && to.pathname === pathname && to.search === search;
  return samePage ? null : link;
}

/** While `dirty`: reloads, closing the tab and links ask first. Next's
 * `onNavigate` would have to be set on every link in the app, so clicks are
 * caught here before React sees them. The browser's Back button is not covered. */
export function useUnsavedGuard(dirty: boolean) {
  useEffect(() => {
    if (!dirty) return;
    const holder = Symbol();
    holders.add(holder);
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    const onClick = (e: MouseEvent) => {
      // One question, however many editors are open: the first listener asks.
      if (e.defaultPrevented || holder !== holders.values().next().value) return;
      if (linkOut(e) && !mayLeave()) {
        e.preventDefault();
        e.stopPropagation();
      }
    };
    window.addEventListener("beforeunload", warn);
    window.addEventListener("click", onClick, true);
    return () => {
      holders.delete(holder);
      window.removeEventListener("beforeunload", warn);
      window.removeEventListener("click", onClick, true);
    };
  }, [dirty]);
}
