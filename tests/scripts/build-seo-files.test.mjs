import assert from "node:assert/strict";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  buildEvaluatedModelsIndex,
  validateLeaderboardCsvs,
} from "../../src/scripts/build-seo-files.mjs";

const REQUIRED_STEMS = [
  "albanian", "belarusian", "bosnian", "bulgarian", "catalan", "croatian",
  "czech", "danish", "dutch", "english", "estonian", "faroese", "finnish",
  "french", "german", "greek", "hungarian", "icelandic", "italian",
  "luxembourgish", "latvian", "lithuanian", "norwegian", "polish",
  "portuguese", "romanian", "serbian", "slovak", "slovene", "spanish",
  "swedish", "ukrainian",
];

async function writeRequiredIndexCsvs(csvDir) {
  for (const stem of REQUIRED_STEMS) {
    for (const kind of ["generative", "all_models"]) {
      await writeFile(
        path.join(csvDir, `${stem}_${kind}_simplified.csv`),
        "model,score\nrepresentative-model,0.75\n",
      );
    }
  }
}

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
          ? /is missing required evaluated-model CSV files/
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
    await writeRequiredIndexCsvs(csvDir);
    await writeFile(path.join(csvDir, "leaderboard.csv"), "");
    await assert.rejects(
      validateLeaderboardCsvs({ csvDir }),
      /contains empty required leaderboard CSV files/,
    );
  } finally {
    await removeTemporaryDir(root);
  }
});

test("builds accept complete index data and optional user-facing variants", async () => {
  const { root, csvDir } = await temporaryCsvDir();
  try {
    await mkdir(csvDir);
    await writeRequiredIndexCsvs(csvDir);
    await writeFile(
      path.join(csvDir, "danish_generative.csv"),
      "model,score\nrepresentative-model,0.75\n",
    );
    assert.deepEqual(
      await validateLeaderboardCsvs({ csvDir }),
      ["danish_generative.csv"],
    );
    const modelIndex = await buildEvaluatedModelsIndex(csvDir);
    assert.ok(
      modelIndex["representative-model"].includes(
        "Scandinavian languages (Danish, Faroese, Icelandic, Norwegian, Swedish)",
      ),
    );
    assert.ok(modelIndex["representative-model"].includes("Albanian"));
  } finally {
    await removeTemporaryDir(root);
  }
});
