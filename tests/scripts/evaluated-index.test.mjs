import test from "node:test";
import assert from "node:assert/strict";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { buildEvaluatedModelsIndex } from "../../src/scripts/build-seo-files.mjs";

test("evaluated-model indexing rejects missing leaderboard inputs", async () => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), "euroeval-index-"));
  try {
    await assert.rejects(
      buildEvaluatedModelsIndex(directory, { requireComplete: true }),
      { code: "ENOENT" },
    );
    await assert.rejects(buildEvaluatedModelsIndex(directory), { code: "ENOENT" });
  } finally {
    await fs.rm(directory, { recursive: true, force: true });
  }
});
