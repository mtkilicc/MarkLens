import assert from 'node:assert/strict';
import { test } from 'node:test';
import { folderName, remapPath, renameSelectionEnd } from '../web/src/file-tree.js';

test('a moved path and everything in it follow, a neighbour with the same start does not', () => {
  assert.equal(remapPath('/w/a', '/w/a', '/w/b'), '/w/b');
  assert.equal(remapPath('/w/a/x/n.md', '/w/a', '/w/b'), '/w/b/x/n.md');
  assert.equal(remapPath('/w/a-old/n.md', '/w/a', '/w/b'), '/w/a-old/n.md');
  assert.equal(remapPath('/w/a.md', '/w/a', '/w/b'), '/w/a.md');
  assert.equal(remapPath('C:\\w\\a\\n.md', 'C:\\w\\a', 'C:\\w\\b'), 'C:/w/b/n.md');
  assert.equal(remapPath('', '/w/a', '/w/b'), '');
});

test('renaming selects the name without the extension', () => {
  assert.equal(renameSelectionEnd('plan.v2.md', false), 7);
  assert.equal(renameSelectionEnd('v1.2', true), 4);
  assert.equal(renameSelectionEnd('README', false), 6);
});

test('a saved file is described by the name of its folder', () => {
  assert.equal(folderName('/w/Notes/plan.pdf'), 'Notes');
  assert.equal(folderName('C:\\w\\Notes\\plan.pdf'), 'Notes');
  assert.equal(folderName('/plan.pdf'), '/');
  assert.equal(folderName('C:\\plan.pdf'), 'C:/');
});
