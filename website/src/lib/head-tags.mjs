const REQUIRED = [
	'title',
	'description',
	'canonical',
	'og:type',
	'og:title',
	'og:description',
	'og:image',
	'og:image:alt',
	'twitter:card',
	'twitter:image',
	'twitter:image:alt',
];
const SINGLE_LINKS = ['canonical', 'sitemap', 'apple-touch-icon'];
const TAG = /<(title|meta|link)\b((?:[^>"']|"[^"]*"|'[^']*')*)>([^<]*)/gi;

function attr(attrs, name) {
	return attrs.match(new RegExp(`\\s${name}=(["'])(.*?)\\1`, 'is'))?.[2];
}

/** Problems with the head of one built page: missing, empty or duplicate tags. */
export function headTagProblems(html) {
	const head = html.split(/<\/head>/i)[0].replace(/<!--.*?-->|<(script|style)\b.*?<\/\1>/gis, '');
	const counts = new Map(REQUIRED.map((name) => [name, 0]));
	const problems = [];
	for (const [, tag, attrs, text] of head.matchAll(TAG)) {
		// Astro redirect stubs are not pages.
		if (attr(attrs, 'http-equiv') === 'refresh') return [];
		const isTitle = tag.toLowerCase() === 'title';
		const name = isTitle
			? 'title'
			: (attr(attrs, 'property') ?? attr(attrs, 'name') ?? attr(attrs, 'rel'));
		// Astro and Starlight each add their own generator tag.
		if (!name || name === 'generator') continue;
		if (tag.toLowerCase() === 'link' && !SINGLE_LINKS.includes(name)) continue;
		const value = isTitle ? text : (attr(attrs, 'content') ?? attr(attrs, 'href'));
		if (!value?.trim()) problems.push(`empty ${name}`);
		counts.set(name, (counts.get(name) ?? 0) + 1);
	}
	for (const [name, count] of counts) {
		if (count !== 1) problems.push(count === 0 ? `missing ${name}` : `${count} × ${name}`);
	}
	return problems;
}
