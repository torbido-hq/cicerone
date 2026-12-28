#!/usr/bin/env node
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { headTagProblems } from "../src/lib/head-tags.mjs";

const dist = join(import.meta.dirname, "../dist");
const pages = readdirSync(dist, { recursive: true }).filter((name) => name.endsWith(".html"));
if (pages.length === 0) throw new Error(`no HTML pages in ${dist}`);

let failed = false;
for (const page of pages) {
  const problems = headTagProblems(readFileSync(join(dist, page), "utf8"));
  if (problems.length === 0) continue;
  failed = true;
  console.error(`${page}: ${problems.join(", ")}`);
}
if (failed) process.exit(1);
console.log(`checked head tags on ${pages.length} pages`);
