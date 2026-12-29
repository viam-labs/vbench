import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const site = fileURLToPath(new URL('../', import.meta.url));

function writeJson(path, data) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify(data));
}

function attribute(tag, name) {
  return new RegExp(`\\s${name}="([^"]*)"`).exec(tag)?.[1];
}

test('suite cards and compact results preserve task and score identity', t => {
  const root = mkdtempSync(join(tmpdir(), 'vbench-suite-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));

  // Build the actual pages with an isolated fixture, not published scores or membership.
  for (const name of ['package.json', 'src']) {
    cpSync(join(site, name), join(root, name), { recursive: true });
  }
  symlinkSync(join(site, 'node_modules'), join(root, 'node_modules'), 'junction');
  writeFileSync(join(root, 'astro.config.mjs'),
    `export default { cacheDir: './.cache/astro', vite: { cacheDir: './.cache/vite' } };`);
  const { preview_image, preview_video, ...task } = JSON.parse(
    readFileSync(join(site, 'tasks/clutter-pick.json'), 'utf8'),
  );
  for (const src of new Set([preview_image.src, preview_video.src, preview_video.poster])) {
    const dest = join(root, 'public', src);
    mkdirSync(dirname(dest), { recursive: true });
    cpSync(join(site, 'public', src), dest);
  }
  const fixtures = [
    { id: 'passed', title: 'Full success', media: { preview_image, preview_video }, scores: [{ pass: true }, { pass: true }] },
    { id: 'failed', title: 'Failed attempts', media: { preview_video }, scores: [{ pass: false }, { pass: true, error: 'timed out' }] },
    { id: 'mixed', title: 'Mixed attempts', scores: [{ pass: true }, { pass: false }, { pass: false }] },
    { id: 'empty', title: 'Empty batch', scores: [] },
    { id: 'missing', title: 'Missing batch' },
  ];
  for (const { id, title, media, scores } of fixtures) {
    writeJson(join(root, 'tasks', `${id}.json`), { ...task, title, ...media });
    if (scores) {
      const targetEntry = id === 'mixed' ? 'scores/check/reference-extra' : 'scores/check/reference';
      writeJson(join(root, targetEntry, `${id}.json`), { scores });
    }
  }
  writeJson(join(root, 'suites/check.json'), {
    title: 'Suite rendering fixture', description: 'Example tasks', tasks: fixtures.map(({ id }) => id),
  });
  writeJson(join(root, 'scores/check/reference/entry.json'), {
    alias: 'Reference controller',
    policy: { kind: 'reference', module: { name: 'Primary reference', url: 'https://example.com/reference' } },
  });
  writeJson(join(root, 'scores/check/reference-extra/entry.json'), {
    alias: 'Reference controller',
    policy: { kind: 'reference', module: { name: 'Extra reference', url: 'https://example.com/reference-extra' } },
  });
  writeJson(join(root, 'scores/check/base/entry.json'), {
    policy: {
      kind: 'checkpoint',
      label: 'pi0.5',
      checkpoint: { name: 'Model', url: 'https://example.com/model' },
      inference_module: { name: 'Runtime', url: 'https://example.com/runtime' },
    },
  });

  writeJson(join(root, 'scores/check/finetuned/entry.json'), {
    policy: {
      kind: 'finetuned',
      model: { name: 'Adapted model', url: 'https://example.com/adapted' },
      base_model: { name: 'Model', url: 'https://example.com/model' },
      inference_module: { name: 'Runtime', url: 'https://example.com/runtime' },
    },
  });

  execFileSync('npm', ['run', 'build'], {
    cwd: root, env: { ...process.env, ASTRO_TELEMETRY_DISABLED: '1' },
  });
  const page = readFileSync(join(root, 'dist/suite/check/index.html'), 'utf8');
  const tableHead = page.match(/<thead\b[^>]*>(.*?)<\/thead>/s)[1];
  assert.deepEqual(Array.from(tableHead.matchAll(/<th\b[^>]*>([^<]+)<\/th>/g), m => m[1]), [
    'Rank', 'Policy', 'Mean pass rate', 'Tasks evaluated', 'Task results',
  ]);

  const cards = page.match(/<ul\b[^>]*class="task-cards"[^>]*>(.*?)<\/ul>/s)[1];
  assert.deepEqual(Array.from(cards.matchAll(/<img\b[^>]*>/g), ([tag]) => [attribute(tag, 'src'), attribute(tag, 'alt')]), [
    [preview_image.src, preview_image.alt],
    [preview_video.poster, 'Preview of Failed attempts'],
  ]);
  assert.deepEqual(Array.from(cards.matchAll(/class="task-number"[^>]*>(\d+)\.<\/span>\s*<a\b[^>]*>([^<]+)<\/a>/g), m => m.slice(1)), [
    ['1', 'Full success'], ['2', 'Failed attempts'], ['3', 'Mixed attempts'], ['4', 'Empty batch'], ['5', 'Missing batch'],
  ]);

  const tableBody = page.match(/<tbody\b[^>]*>(.*?)<\/tbody>/s)[1];
  const rows = Array.from(tableBody.matchAll(/<tr\b[^>]*>(.*?)<\/tr>/gs), m => m[1]);
  assert.equal(rows.length, 3, 'aliased reference entries merge into a single suite row');
  const [scored, unranked, finetuned] = rows;
  assert.match(scored, /class="policy-name"[^>]*>\s*<span[^>]*>Reference controller<\/span>\s*<span class="policy-tag"[^>]*>Reference<\/span>\s*<\/div>/);
  const mixedTaskPage = readFileSync(join(root, 'dist/task/mixed/index.html'), 'utf8');
  assert.match(mixedTaskPage, /<a href="https:\/\/example\.com\/reference-extra"[^>]*>Extra reference<\/a>/);
  assert.doesNotMatch(scored, /class="policy-meta"/);
  assert.doesNotMatch(unranked, /policy-tag/);
  assert.match(unranked, /class="policy-name"[^>]*>\s*<span[^>]*>pi0\.5<\/span>\s*<\/div>\s*<div class="policy-meta"[^>]*>\s*<div[^>]*>checkpoint\s*<a[^>]*>Model<\/a><\/div>\s*<div[^>]*>inference runner\s*<a[^>]*>Runtime<\/a><\/div>/);
  assert.match(finetuned, /class="policy-name"[^>]*>\s*<a[^>]*>Adapted model<\/a>\s*<span class="policy-tag"[^>]*>Fine-tuned<\/span>\s*<\/div>\s*<div class="policy-meta"[^>]*>\s*<div[^>]*>based on\s*<a[^>]*>Model<\/a><\/div>\s*<div[^>]*>inference runner\s*<a[^>]*>Runtime<\/a><\/div>/);
  assert.match(scored, /<td\b[^>]*>26\.7%<\/td>\s*<td\b[^>]*>3 \/ 5<\/td>/);
  assert.match(unranked, /<td\b[^>]*>0 \/ 5<\/td>/);
  assert.deepEqual(Array.from(
    scored.matchAll(/<a\b(?=[^>]*class="result-marker )([^>]+)>(\d+)\s*<span\b[^>]*>([^<]+)<\/span><\/a>/g),
    ([, attrs, index, symbol]) => [attribute(attrs, 'href'), attribute(attrs, 'aria-label'), index, symbol],
  ), [
    ['/task/passed', '1. Full success: 2/2 passed (100.0%)', '1', '✓'],
    ['/task/failed', '2. Failed attempts: 0/2 passed (0.0%)', '2', '×'],
    ['/task/mixed', '3. Mixed attempts: 1/3 passed (33.3%)', '3', '◐'],
    ['/task/empty', '4. Empty batch: Not evaluated', '4', '—'],
    ['/task/missing', '5. Missing batch: Not evaluated', '5', '—'],
  ]);
  for (const meaning of ['All passed', 'Some passed', 'None passed', 'Not evaluated']) {
    assert.ok(page.includes(`</span> ${meaning}</li>`), `visible legend includes “${meaning}”`);
  }
});
