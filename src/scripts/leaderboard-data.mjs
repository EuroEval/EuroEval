import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { validateLeaderboardCsvs } from "./build-seo-files.mjs";

const GENERATED_FILES = ["category-ranked.json", "task-metrics.json"];
const LEADERBOARD_CATEGORIES = new Set([
  "all_models",
  "chat",
  "generative",
  "understanding",
]);
const MANIFEST_VERSION = 1;

async function readPublished(origin) {
  const response = await fetch(new URL("manifest.json", origin));
  if (!response.ok)
    throw new Error(`Leaderboard snapshot unavailable: ${response.status}`);
  const manifest = await response.json();
  if (manifest.version !== MANIFEST_VERSION || !Array.isArray(manifest.files)) {
    throw new Error("Invalid leaderboard snapshot manifest");
  }
  const seen = new Set();
  const files = new Map();
  for (const entry of manifest.files) {
    const name = entry.path;
    if (
      !Number.isSafeInteger(entry.bytes) ||
      entry.bytes < 0 ||
      typeof entry.sha256 !== "string" ||
      !/^[a-f0-9]{64}$/.test(entry.sha256)
    ) {
      throw new Error(`Invalid leaderboard snapshot metadata: ${name}`);
    }
    if (
      typeof name !== "string" ||
      !/^(csv\/[A-Za-z0-9_.-]+\.(csv|json)|generated\/(category-ranked|task-metrics)\.json)$/.test(
        name,
      ) ||
      seen.has(name)
    ) {
      throw new Error(`Unsafe or duplicate leaderboard snapshot path: ${name}`);
    }
    seen.add(name);
    const result = await fetch(new URL(name, origin));
    if (!result.ok)
      throw new Error(`Leaderboard snapshot file unavailable: ${name}`);
    const data = Buffer.from(await result.arrayBuffer());
    if (
      data.length !== entry.bytes ||
      crypto.createHash("sha256").update(data).digest("hex") !== entry.sha256
    ) {
      throw new Error(`Leaderboard snapshot checksum mismatch: ${name}`);
    }
    if (name.endsWith(".json")) JSON.parse(data.toString("utf8"));
    files.set(name, data);
  }
  for (const name of GENERATED_FILES.map((file) => `generated/${file}`)) {
    if (!seen.has(name))
      throw new Error(`Leaderboard snapshot missing ${name}`);
  }
  if (
    ![...seen].some((name) => name.startsWith("csv/") && name.endsWith(".csv"))
  ) {
    throw new Error("Leaderboard snapshot contains no CSV files");
  }
  return files;
}

async function captureLocal(root) {
  const files = new Map();
  const csvDir = path.join(root, "src/frontend/csv");
  const entries = await fs.readdir(csvDir, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isFile() || !/\.(csv|json)$/.test(entry.name)) continue;
    if (!/^[A-Za-z0-9_.-]+\.(csv|json)$/.test(entry.name)) {
      throw new Error(`Unsafe local leaderboard filename: ${entry.name}`);
    }
    files.set(
      `csv/${entry.name}`,
      await fs.readFile(path.join(csvDir, entry.name)),
    );
  }
  for (const file of GENERATED_FILES) {
    files.set(
      `generated/${file}`,
      await fs.readFile(path.join(root, "src/frontend/generated", file)),
    );
  }
  return files;
}

function parseGeneratedJson(data, filename) {
  if (!data) throw new Error(`Leaderboard data missing generated/${filename}`);
  try {
    return JSON.parse(data.toString("utf8"));
  } catch (error) {
    throw new Error(`Invalid generated/${filename}: ${error.message}`);
  }
}

function validateGeneratedData(categoryRanked, taskMetrics) {
  if (
    !categoryRanked ||
    typeof categoryRanked !== "object" ||
    Array.isArray(categoryRanked) ||
    !Object.keys(categoryRanked).length
  ) {
    throw new Error(
      "Invalid category-ranked.json: expected a non-empty object",
    );
  }
  for (const [stem, categories] of Object.entries(categoryRanked)) {
    if (
      !/^[a-z0-9_-]+$/.test(stem) ||
      !categories ||
      typeof categories !== "object" ||
      Array.isArray(categories) ||
      !Object.keys(categories).length ||
      Object.entries(categories).some(
        ([category, value]) =>
          !LEADERBOARD_CATEGORIES.has(category) || typeof value !== "boolean",
      )
    ) {
      throw new Error(`Invalid category-ranked.json entry: ${stem}`);
    }
  }
  if (
    !taskMetrics ||
    typeof taskMetrics !== "object" ||
    Array.isArray(taskMetrics) ||
    !Object.keys(taskMetrics).length ||
    Object.values(taskMetrics).some(
      (metrics) =>
        !Array.isArray(metrics) ||
        !metrics.length ||
        metrics.some((metric) => typeof metric !== "string" || !metric.trim()),
    )
  ) {
    throw new Error(
      "Invalid task-metrics.json: expected non-empty string arrays",
    );
  }
}

function makeManifest(files) {
  return {
    version: MANIFEST_VERSION,
    files: [...files]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, data]) => ({
        path: name,
        bytes: data.length,
        sha256: crypto.createHash("sha256").update(data).digest("hex"),
      })),
  };
}

export async function prepareLeaderboardData({ root, publishedOrigin } = {}) {
  if (!root) throw new Error("root is required");
  const files = publishedOrigin
    ? await readPublished(
        publishedOrigin.endsWith("/") ? publishedOrigin : `${publishedOrigin}/`,
      )
    : await captureLocal(root);
  const generated = new Map(
    [...files].filter(([name]) => name.startsWith("generated/")),
  );
  const categoryRanked = parseGeneratedJson(
    generated.get("generated/category-ranked.json"),
    "category-ranked.json",
  );
  const taskMetrics = parseGeneratedJson(
    generated.get("generated/task-metrics.json"),
    "task-metrics.json",
  );
  validateGeneratedData(categoryRanked, taskMetrics);
  const categoryJsonFiles = new Set();
  for (const [stem, categories] of Object.entries(categoryRanked)) {
    for (const [category, isAvailable] of Object.entries(categories)) {
      const names = [
        `csv/${stem}_${category}.csv`,
        `csv/${stem}_${category}_simplified.csv`,
        `csv/${stem}_${category}.json`,
      ];
      categoryJsonFiles.add(names[2]);
      const present = names.filter((name) => files.has(name));
      if (isAvailable && present.length !== names.length) {
        const missing = names.find((name) => !files.has(name));
        throw new Error(`Leaderboard data missing ${missing}`);
      }
      if (!isAvailable && present.length > 0 && present.length !== names.length) {
        throw new Error(
          `Leaderboard data contains an incomplete ${stem}_${category} asset set`,
        );
      }
    }
  }
  for (const name of files.keys()) {
    if (
      name.startsWith("csv/") &&
      name.endsWith(".json") &&
      !categoryJsonFiles.has(name)
    ) {
      throw new Error(`Leaderboard data contains undeclared file ${name}`);
    }
  }
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "euroeval-leaderboard-"));
  const csvDir = path.join(dir, "csv");
  const generatedDir = path.join(dir, "generated");
  await fs.mkdir(csvDir);
  await fs.mkdir(generatedDir);
  for (const [name, data] of files) {
    if (name.endsWith(".json")) JSON.parse(data.toString("utf8"));
    const destination = path.join(dir, name);
    await fs.writeFile(destination, data);
  }
  try {
    await validateLeaderboardCsvs({ csvDir });
  } catch (error) {
    await fs.rm(dir, { recursive: true, force: true });
    throw error;
  }
  let outputDirectory = path.join(root, "dist");
  const cleanup = () => fs.rm(dir, { recursive: true, force: true });
  const plugin = {
    name: "euroeval:leaderboard-data",
    configResolved(config) {
      outputDirectory = path.resolve(config.root, config.build.outDir);
    },
    buildEnd(error) {
      if (error) return cleanup();
    },
    closeBundle: {
      order: "post",
      async handler() {
        const output = path.join(outputDirectory, "leaderboard-data");
        await fs.mkdir(output, { recursive: true });
        const manifest = makeManifest(files);
        for (const [name, data] of files) {
          const destination = path.join(output, name);
          await fs.mkdir(path.dirname(destination), { recursive: true });
          await fs.writeFile(destination, data);
        }
        await fs.writeFile(
          path.join(output, "manifest.json"),
          JSON.stringify(manifest, null, 2) + "\n",
        );
        await cleanup();
      },
    },
  };
  return { csvDir, generatedDir, plugin };
}
