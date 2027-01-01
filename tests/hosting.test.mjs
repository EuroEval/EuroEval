import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";

const origin = process.env.HOSTING_BASE_URL ?? "http://127.0.0.1:3003";
const get = (path) => fetch(new URL(path, origin));

test("deep links serve the application without caching stale HTML", async () => {
  for (const path of [
    "/",
    "/api",
    "/evaluation-queue",
    "/leaderboards/european?embed=1",
  ]) {
    const response = await get(path);
    assert.equal(response.status, 200, path);
    assert.match(response.headers.get("cache-control"), /no-cache/);
    assert.match(await response.text(), /<title>EuroEval/);
  }
});

test("missing assets and provider metadata do not serve the application", async () => {
  for (const path of [
    "/assets/nonexistent.js",
    "/leaderboard-data/missing.json",
    "/_headers",
  ]) {
    assert.equal((await get(path)).status, 404, path);
  }
});

test("leaderboard snapshots preserve checksums and downloads", async () => {
  const response = await get("/leaderboard-data/manifest.json");
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  const manifest = await response.json();
  const entry = manifest.files.find(
    ({ path }) => path.startsWith("csv/") && path.endsWith(".csv"),
  );
  assert.ok(entry);
  const file = await get("/leaderboard-data/" + entry.path);
  assert.equal(file.status, 200);
  const bytes = Buffer.from(await file.arrayBuffer());
  assert.equal(bytes.length, entry.bytes);
  assert.equal(createHash("sha256").update(bytes).digest("hex"), entry.sha256);
  const download = await get("/leaderboards-csv/" + entry.path.slice(4));
  assert.equal(download.status, 200);
  assert.equal(download.headers.get("content-disposition"), "attachment");
  assert.match(
    download.headers.get("content-type"),
    /^text\/csv; charset=utf-8$/,
  );
});

test("SEO metadata retains its content type", async () => {
  for (const [path, type] of [
    ["/sitemap.xml", "application/xml"],
    ["/llms.txt", "text/markdown"],
    ["/robots.txt", "text/plain"],
  ]) {
    const response = await get(path);
    assert.equal(response.status, 200, path);
    assert.equal(
      response.headers.get("content-type"),
      type + "; charset=utf-8",
    );
  }
});
