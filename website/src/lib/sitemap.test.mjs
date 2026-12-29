import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import {
	OPENAPI_SITEMAP_URL,
	applySitemapLastmod,
	articlePathFromFilename,
	articleSitemapLastmods,
	docsSitemapLastmods,
	frontmatterLastmod,
	mergeLastmods,
} from './sitemap.mjs';

// Set inside git hooks; they would point the temporary repositories below at the real one.
for (const name of ['GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE']) delete process.env[name];

test('frontmatterLastmod prefers lastUpdated over date', () => {
	const published = new Date('2026-08-20T00:00:00.000Z');
	const updated = new Date('2026-08-24T00:00:00.000Z');
	assert.equal(frontmatterLastmod({ date: published, lastUpdated: updated }), updated);
	assert.equal(frontmatterLastmod({ date: published, lastUpdated: true }), published);
	assert.equal(frontmatterLastmod({ date: published }), published);
	assert.equal(frontmatterLastmod({}), undefined);
});

test('articlePathFromFilename is the public articles URL', () => {
	assert.equal(
		articlePathFromFilename('a-nightly-table-next-to-your-orders.md'),
		'/articles/a-nightly-table-next-to-your-orders/',
	);
});

test('articleSitemapLastmods maps the article URL to lastUpdated', () => {
	const dir = mkdtempSync(join(tmpdir(), 'cicerone-sitemap-'));
	writeFileSync(
		join(dir, 'a-nightly-table-next-to-your-orders.md'),
		`---
title: A nightly table next to your orders
date: 2026-08-20
lastUpdated: 2026-08-24
---
Body
`,
	);
	const lastmods = articleSitemapLastmods(dir);
	const lastmod = lastmods.get('https://cicerone.dev/articles/a-nightly-table-next-to-your-orders/');
	assert.ok(lastmod instanceof Date);
	assert.equal(lastmod.toISOString(), '2026-08-24T00:00:00.000Z');
});

test('applySitemapLastmod copies lastmod onto a matching item', () => {
	const lastmod = new Date('2026-08-24T00:00:00.000Z');
	const url = 'https://cicerone.dev/articles/a-nightly-table-next-to-your-orders/';
	const lastmods = new Map([[url, lastmod]]);
	assert.deepEqual(applySitemapLastmod({ url, changefreq: 'weekly' }, lastmods), {
		url,
		changefreq: 'weekly',
		lastmod,
	});
	assert.deepEqual(applySitemapLastmod({ url: 'https://cicerone.dev/tutorial/' }, lastmods), {
		url: 'https://cicerone.dev/tutorial/',
	});
});

test('docsSitemapLastmods stamps each doc from its own last commit', () => {
	const dir = mkdtempSync(join(tmpdir(), 'cicerone-docs-'));
	const git = (args, date) =>
		execFileSync('git', ['-c', 'user.name=t', '-c', 'user.email=t@example.com', ...args], {
			cwd: dir,
			env: { ...process.env, GIT_COMMITTER_DATE: date },
		});
	const commit = (name, date) => {
		writeFileSync(join(dir, name), `# ${date}\n`);
		git(['add', name]);
		git(['-c', 'commit.gpgsign=false', 'commit', '-qm', name], date);
	};
	git(['init', '-q']);
	commit('how-it-works.md', '2026-08-01T10:00:00Z');
	commit('how-it-works.md', '2026-08-20T10:00:00Z');
	commit('tutorial.md', '2026-08-24T10:00:00Z');
	writeFileSync(join(dir, 'architecture.md'), '# Not committed\n');

	const lastmods = docsSitemapLastmods(dir);
	assert.deepEqual(
		[...lastmods].map(([url, date]) => [url, date.toISOString()]),
		[
			['https://cicerone.dev/how-it-works/', '2026-08-20T10:00:00.000Z'],
			['https://cicerone.dev/tutorial/', '2026-08-24T10:00:00.000Z'],
		],
	);
});

test('docsSitemapLastmods fails when git cannot read the history', () => {
	const dir = mkdtempSync(join(tmpdir(), 'cicerone-docs-'));
	writeFileSync(join(dir, 'how-it-works.md'), '# How\n');
	assert.throws(() => docsSitemapLastmods(dir), /git log/);
});

test('mergeLastmods prefers later maps', () => {
	const older = new Date('2026-08-01T00:00:00.000Z');
	const newer = new Date('2026-08-24T00:00:00.000Z');
	const merged = mergeLastmods(
		new Map([['https://cicerone.dev/how-it-works/', older]]),
		new Map([['https://cicerone.dev/how-it-works/', newer]]),
	);
	assert.equal(merged.get('https://cicerone.dev/how-it-works/'), newer);
	assert.equal(OPENAPI_SITEMAP_URL, 'https://cicerone.dev/openapi/');
});
