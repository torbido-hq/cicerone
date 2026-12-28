import assert from 'node:assert/strict';
import { test } from 'node:test';

import { headTagProblems } from './head-tags.mjs';

const head = `<title>Page</title>
<meta name="description" content="A > B">
<link rel="canonical" href="https://cicerone.dev/page/">
<meta property="og:type" content="article"><meta property="og:title" content="Page">
<meta property="og:description" content="A > B"><meta property="og:image" content="/a.png">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="/a.png">
<meta property="og:image:alt" content="A"><meta name="twitter:image:alt" content="A">
<link rel="apple-touch-icon" href="/icon.png">
<!-- <meta property="og:image" content="/old.png"> -->
<meta name="generator" content="Astro"><meta name="generator" content="Starlight">
<link rel="preconnect" href="https://a.example"><link rel="preconnect" href="https://b.example">`;
const page = (extra = '') =>
	`<!doctype html><html><head>${head}${extra}</head><body><svg><title>Icon</title></svg></body></html>`;

test('headTagProblems accepts one of each tag', () => {
	assert.deepEqual(headTagProblems(page()), []);
});

test('headTagProblems reports duplicates', () => {
	assert.deepEqual(
		headTagProblems(
			page(
				'<title>Other</title><link rel="canonical" href="/b/"><meta property="og:image" content="/b.png"><meta name="twitter:image" content="/b.png">',
			),
		),
		['2 × title', '2 × canonical', '2 × og:image', '2 × twitter:image'],
	);
});

test('headTagProblems reports duplicates of tags that are not required', () => {
	assert.deepEqual(headTagProblems(page('<link rel="apple-touch-icon" href="/b.png">')), [
		'2 × apple-touch-icon',
	]);
});

test('headTagProblems reports a missing required tag', () => {
	assert.deepEqual(headTagProblems(page().replace('<title>Page</title>', '')), ['missing title']);
	assert.deepEqual(
		headTagProblems(page().replace('<meta property="og:image:alt" content="A">', '')),
		['missing og:image:alt'],
	);
});

test('headTagProblems reports empty tags', () => {
	const html = page()
		.replace('<title>Page</title>', '<title></title>')
		.replace('name="description" content="A > B"', 'name="description" content=""');
	assert.deepEqual(headTagProblems(html), ['empty title', 'empty description']);
});

test('headTagProblems skips redirect stubs', () => {
	assert.deepEqual(
		headTagProblems('<title>Redirecting</title><meta http-equiv="refresh" content="0;url=/a/">'),
		[],
	);
});
