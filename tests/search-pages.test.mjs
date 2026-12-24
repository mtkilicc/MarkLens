import test from 'node:test';
import assert from 'node:assert/strict';
import { SEARCH_PAGE_SIZE, takeNewResults } from '../web/src/search-pages.js';

const hits = (...names) => names.map((name) => ({ path: `/notes/${name}.md`, contentKey: name }));
const names = (list) => list.map((h) => h.path.slice(7, -3)).join('');

test('First page shows the limit and knows that there is more', () => {
  const shown = new Set();
  const all = Array.from({ length: SEARCH_PAGE_SIZE + 1 }, (_, i) => ({ path: `/n/${i}.md`, contentKey: String(i) }));
  const { fresh, hasMore } = takeNewResults(shown, all, SEARCH_PAGE_SIZE);
  assert.equal(fresh.length, SEARCH_PAGE_SIZE);
  assert.equal(shown.size, SEARCH_PAGE_SIZE);
  assert.equal(hasMore, true);
  assert.equal(takeNewResults(new Set(), all.slice(1), SEARCH_PAGE_SIZE).hasMore, false);
});

test('A result that moves up between pages is neither lost nor shown twice', () => {
  const shown = new Set();
  assert.equal(names(takeNewResults(shown, hits('a', 'b', 'c'), 2).fresh), 'ab');
  // `x` was not among the first results and now ranks first, which pushes `b` and `c` down.
  const next = takeNewResults(shown, hits('x', 'a', 'b', 'c', 'd'), 4);
  assert.equal(names(next.fresh), 'xc');
  assert.equal(next.hasMore, true);
  const last = takeNewResults(shown, hits('x', 'a', 'b', 'c', 'd'), 6);
  assert.equal(names(last.fresh), 'd');
  assert.equal(last.hasMore, false);
});

test('Another copy of a text on screen is not added, another section of its note is', () => {
  const shown = new Set();
  takeNewResults(shown, [{ path: '/archive/a.md', contentKey: 'intro' }], 1);
  const next = [{ path: '/active/a.md', contentKey: 'intro' }, { path: '/active/a.md', contentKey: 'usage' }];
  assert.deepEqual(takeNewResults(shown, next, 5).fresh, [next[1]]);
});
