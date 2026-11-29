import assert from "node:assert/strict";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { validateLeaderboardCsvs } from "../../src/scripts/build-seo-files.mjs";

async function temporaryCsvDir() {
  const root = await mkdtemp(path.join(os.tmpdir(), "euroeval-seo-"));
  const csvDir = path.join(root, "csv");
  return { root, csvDir };
}

async function removeTemporaryDir(root) {
  await rm(root, { recursive: true, force: true });
}

test("static builds reject missing or empty CSV directories", async () => {
  for (const createDirectory of [false, true]) {
    const { root, csvDir } = await temporaryCsvDir();
    try {
      if (createDirectory) await mkdir(csvDir);
      await assert.rejects(
        validateLeaderboardCsvs({ csvDir }),
        createDirectory
          ? /contains no required leaderboard CSV files/
          : /is missing.*Generate leaderboard CSVs/,
      );
    } finally {
      await removeTemporaryDir(root);
    }
  }
});

test("static builds reject zero-byte leaderboard CSVs", async () => {
  const { root, csvDir } = await temporaryCsvDir();
  try {
    await mkdir(csvDir);
    await writeFile(path.join(csvDir, "leaderboard.csv"), "");
    await assert.rejects(
      validateLeaderboardCsvs({ csvDir }),
      /contains empty required leaderboard CSV files/,
    );
  } finally {
    await removeTemporaryDir(root);
  }
});

test("builds accept an existing user-facing CSV", async () => {
  const { root, csvDir } = await temporaryCsvDir();
  try {
    await mkdir(csvDir);
    await writeFile(path.join(csvDir, "leaderboard.csv"), "model,score\n");
    assert.deepEqual(
      await      validateLeaderboardCsvs({ csvDir }),
["leaderboard.csv"],
    );
  } finally {
    await removeTemporaryDir(root);
  }
});
