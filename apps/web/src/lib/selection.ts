/** Which list item is selected when a page can be opened with a `?run=` /
 * `?model=` deep link (e.g. from a plan step's "Changed:" links). */

export type Pick = { id: string; urlAtPick: string | null };

/** The URL selects an item until the user picks another one by hand. A pick is
 * only honoured while the URL is what it was when they made it; if the URL
 * changes afterwards (a new deep link, in-app), the URL wins again. */
export function resolveSelection(fromUrl: string | null, pick: Pick | null): string | null {
  return pick && pick.urlAtPick === fromUrl ? pick.id : fromUrl;
}
