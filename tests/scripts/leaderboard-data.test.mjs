import assert from "node:assert/strict";
import {
  cp,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { prepareLeaderboardData } from "../../src/scripts/leaderboard-data.mjs";

const REPO_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const CSV = "model,score\nfixture,0.75\n";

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
  for (const [stem, flags] of Object.entries(categories)) {
    for (const [category, ranked] of Object.entries(flags)) {
      if (!ranked) continue;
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

test("local snapshot captures the published inputs without modifying them", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "euroeval-snapshot-"));
  try {
    const { csvDir, generatedDir } = await createSnapshot(root);
    const original = await readFile(
      path.join(csvDir, "albanian_generative.csv"),
    );
    const prepared = await prepareLeaderboardData({ root });
    assert.equal(
      await readFile(
        path.join(prepared.csvDir, "albanian_generative.csv"),
        "utf8",
      ),
      CSV,
    );
    assert.equal(
      await readFile(
        path.join(prepared.generatedDir, "task-metrics.json"),
        "utf8",
      ),
      await readFile(path.join(generatedDir, "task-metrics.json"), "utf8"),
    );
    assert.deepEqual(
      await readFile(path.join(csvDir, "albanian_generative.csv")),
      original,
    );
    assert.deepEqual(
      (await readdir(csvDir)).sort(),
      (await readdir(path.join(root, "src/frontend/csv"))).sort(),
    );
    await rm(path.dirname(prepared.csvDir), { recursive: true, force: true });
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test("snapshot preparation rejects missing published category files", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "euroeval-incomplete-"));
  try {
    const { csvDir } = await createSnapshot(root);
    await rm(path.join(csvDir, "albanian_generative.json"));
    await assert.rejects(
      prepareLeaderboardData({ root }),
      /missing csv\/albanian_generative\.json/,
    );
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
