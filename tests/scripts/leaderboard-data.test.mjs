import assert from "node:assert/strict";
import crypto from "node:crypto";
import { createServer } from "node:http";
import {
  cp,
  mkdir,
  mkdtemp,
  realpath,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import seoFiles from "../../src/scripts/build-seo-files.mjs";
import { prepareLeaderboardData } from "../../src/scripts/leaderboard-data.mjs";

const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const CSV = Buffer.from("model,score\nfixture,0.75\n");

async function createSnapshot(root) {
  const csvDir = path.join(root, "src/frontend/csv");
  const generatedDir = path.join(root, "src/frontend/generated");
  await mkdir(csvDir, { recursive: true });
  await mkdir(generatedDir, { recursive: true });
  const categories = JSON.parse(
    await readFile(
      path.join(REPO_ROOT, "src/frontend/generated/category-ranked.json"),
      "utf8",
    ),
  );
  for (const [stem, categoryFlags] of Object.entries(categories)) {
    for (const [category, isAvailable] of Object.entries(categoryFlags)) {
      if (!isAvailable) continue;
      await writeFile(path.join(csvDir, `${stem}_${category}.csv`), CSV);
      await writeFile(
        path.join(csvDir, `${stem}_${category}_simplified.csv`),
        CSV,
      );
      await writeFile(
        path.join(csvDir, `${stem}_${category}.json`),
        JSON.stringify({ annotate: { notes: "fixture" } }),
      );
    }
  }
  for (const name of ["category-ranked.json", "task-metrics.json"]) {
    await cp(
      path.join(REPO_ROOT, "src/frontend/generated", name),
      path.join(generatedDir, name),
    );
  }
  return { csvDir, generatedDir };
}

async function createBuildRoot(root, prepared) {
  const entry = path.join(root, "entry.js");
  await writeFile(
    entry,
    'import categories from "@/generated/category-ranked.json";\n' +
      'import csv from "@/csv/albanian_generative.csv?raw";\n' +
      "export const categoryValue = categories.albanian.generative;\n" +
      "export const csvValue = csv;\n",
  );
  await build({
    configFile: false,
    root,
    plugins: [prepared.plugin, seoFiles({ csvDir: prepared.csvDir })],
    resolve: {
      alias: {
        "@/csv": prepared.csvDir,
        "@/generated": prepared.generatedDir,
      },
    },
    build: {
      outDir: "dist",
      emptyOutDir: true,
      lib: { entry, formats: ["es"], fileName: "fixture" },
    },
  });
  return path.join(root, "dist");
}

async function manifestFor(files) {
  return {
    version: 1,
    files: [...files].map(([name, bytes]) => ({
      path: name,
      bytes: bytes.length,
      sha256: crypto.createHash("sha256").update(bytes).digest("hex"),
    })),
  };
}

async function serveFiles(files, manifest) {
  const server = createServer((request, response) => {
    const name = decodeURIComponent(request.url.slice(1));
    if (name === "manifest.json") {
      if (manifest === null) {
        response.statusCode = 503;
        response.end();
        return;
      }
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify(manifest));
    } else if (files.has(name)) {
      response.end(files.get(name));
    } else {
      response.statusCode = 404;
      response.end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    origin: `http://127.0.0.1:${server.address().port}/`,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

async function readPublishedFiles(root) {
  const { csvDir, generatedDir } = await createSnapshot(root);
  const files = new Map();
  for (const name of await readdir(csvDir)) {
    files.set(`csv/${name}`, await readFile(path.join(csvDir, name)));
  }
  for (const name of ["category-ranked.json", "task-metrics.json"]) {
    files.set(
      `generated/${name}`,
      await readFile(path.join(generatedDir, name)),
    );
  }
  return files;
}

test("local preparation builds a stable complete downloadable snapshot", async () => {
  const root = await realpath(
    await mkdtemp(path.join(os.tmpdir(), "euroeval-snapshot-")),
  );
  try {
    const { csvDir, generatedDir } = await createSnapshot(root);
    const sourceBefore = await readFile(
      path.join(csvDir, "albanian_generative.csv"),
    );
    const prepared = await prepareLeaderboardData({ root });
    const capturedMetrics = await readFile(
      path.join(prepared.generatedDir, "task-metrics.json"),
    );
    assert.deepEqual(
      await readFile(path.join(csvDir, "albanian_generative.csv")),
      sourceBefore,
    );
    assert.deepEqual(
      await readFile(path.join(prepared.csvDir, "albanian_generative.csv")),
      sourceBefore,
    );
    assert.deepEqual(
      await readFile(path.join(prepared.generatedDir, "task-metrics.json")),
      await readFile(path.join(generatedDir, "task-metrics.json")),
    );

    await writeFile(
      path.join(csvDir, "albanian_generative.csv"),
      "changed source",
    );
    await rm(generatedDir, { recursive: true });
    const dist = await createBuildRoot(root, prepared);
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/csv/albanian_generative.csv"),
      ),
      sourceBefore,
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboards-csv/albanian_generative.csv"),
      ),
      sourceBefore,
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/csv/albanian_generative.json"),
      ),
      await readFile(path.join(csvDir, "albanian_generative.json")),
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/generated/task-metrics.json"),
      ),
      capturedMetrics,
    );
    const bundle = await import(
      new URL(`file://${path.join(dist, "fixture.mjs")}`).href
    );
    assert.equal(bundle.categoryValue, true);
    assert.equal(bundle.csvValue, sourceBefore.toString());
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("HTTP preparation and build use only the remote published snapshot", async () => {
  const root = await realpath(
    await mkdtemp(path.join(os.tmpdir(), "euroeval-remote-")),
  );
  const snapshotRoot = await realpath(
    await mkdtemp(path.join(os.tmpdir(), "euroeval-published-")),
  );
  const buildRoot = await realpath(
    await mkdtemp(path.join(os.tmpdir(), "euroeval-vite-")),
  );
  let server;
  try {
    const files = await readPublishedFiles(snapshotRoot);
    const localGeneratedDir = path.join(root, "src/frontend/generated");
    await mkdir(localGeneratedDir, { recursive: true });
    const remoteCsv = Buffer.from("model,score\nremote,0.91\n");
    files.set("csv/albanian_generative.csv", remoteCsv);
    const remoteMetrics = Buffer.from('{"remote-task":["Remote metric"]}\n');
    files.set("generated/task-metrics.json", remoteMetrics);
    await writeFile(
      path.join(localGeneratedDir, "category-ranked.json"),
      '{"local-language":{"chat":true}}',
    );
    await writeFile(
      path.join(localGeneratedDir, "task-metrics.json"),
      '{"stale-task":["Stale metric"]}',
    );
    server = await serveFiles(files, await manifestFor(files));
    const prepared = await prepareLeaderboardData({
      root,
      publishedOrigin: server.origin,
    });
    const dist = await createBuildRoot(buildRoot, prepared);
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/csv/albanian_generative.csv"),
      ),
      remoteCsv,
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboards-csv/albanian_generative.csv"),
      ),
      remoteCsv,
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/generated/task-metrics.json"),
      ),
      remoteMetrics,
    );
    assert.deepEqual(
      await readFile(
        path.join(dist, "leaderboard-data/generated/category-ranked.json"),
      ),
      files.get("generated/category-ranked.json"),
    );
    assert.equal(
      await readFile(path.join(localGeneratedDir, "task-metrics.json"), "utf8"),
      '{"stale-task":["Stale metric"]}',
    );
  } finally {
    if (server) await server.close();
    await rm(root, { recursive: true, force: true });
    await rm(snapshotRoot, { recursive: true, force: true });
    await rm(buildRoot, { recursive: true, force: true });
  }
});

test("HTTP snapshots reject invalid or incomplete remote data", async (t) => {
  const scenarios = [
    "modified file bytes",
    "missing available-category asset",
    "missing false-category table and companion",
    "unsafe path",
    "duplicate path",
    "malformed generated schema",
    "unavailable publication",
  ];
  for (const scenario of scenarios) {
    await t.test(scenario, async () => {
      const root = await mkdtemp(path.join(os.tmpdir(), "euroeval-invalid-"));
      let server;
      try {
        const files = await readPublishedFiles(root);
        let manifest = await manifestFor(files);
        if (scenario === "modified file bytes") {
          files.set(
            "csv/albanian_generative.csv",
            Buffer.from("changed after manifest"),
          );
        } else if (scenario === "missing available-category asset") {
          files.delete("csv/albanian_generative.json");
          manifest = await manifestFor(files);
        } else if (scenario === "missing false-category table and companion") {
          const categories = JSON.parse(
            files.get("generated/category-ranked.json"),
          );
          categories.albanian.chat = false;
          files.set(
            "generated/category-ranked.json",
            Buffer.from(JSON.stringify(categories)),
          );
          files.set("csv/albanian_chat.csv", CSV);
          files.delete("csv/albanian_chat_simplified.csv");
          files.delete("csv/albanian_chat.json");
          manifest = await manifestFor(files);
        } else if (scenario === "unsafe path") {
          manifest.files.push({ ...manifest.files[0], path: "../outside.csv" });
        } else if (scenario === "duplicate path") {
          manifest.files.push({ ...manifest.files[0] });
        } else if (scenario === "malformed generated schema") {
          const malformed = Buffer.from('{"albanian":{"unknown":false}}');
          files.set("generated/category-ranked.json", malformed);
          manifest = await manifestFor(files);
        } else {
          manifest = null;
        }
        server = await serveFiles(files, manifest);
        await assert.rejects(
          prepareLeaderboardData({ root, publishedOrigin: server.origin }),
        );
      } finally {
        if (server) await server.close();
        await rm(root, { recursive: true, force: true });
      }
    });
  }
});
