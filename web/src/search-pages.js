export const SEARCH_PAGE_SIZE = 15;

/**
 * Pick what "Show more" adds to the results on screen.
 *
 * Every page asks again for the whole list from the top, one longer than `limit`. A longer search also
 * weighs more candidates, so a result can move up between pages: comparing with what is on screen, rather
 * than skipping the first N, neither loses nor repeats it. Of several copies of a text the search returns
 * one, and which one can change too, so results are compared by content.
 *
 * `shown` holds the content keys of the results on screen and is updated.
 */
export function takeNewResults(shown, hits, limit) {
  const fresh = [];
  for (const hit of hits.slice(0, limit)) {
    if (shown.has(hit.contentKey)) continue;
    shown.add(hit.contentKey);
    fresh.push(hit);
  }
  return { fresh, hasMore: hits.length > limit };
}
