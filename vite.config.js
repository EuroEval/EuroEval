import { defineConfig, searchForWorkspaceRoot } from "vite";
import vue from "@vitejs/plugin-vue";
import fs from "fs";
import path from "path";
import seoFiles from "./src/scripts/build-seo-files.mjs";
import apiReference from "./src/scripts/build-api-reference.mjs";
import { prepareLeaderboardData } from "./src/scripts/leaderboard-data.mjs";

function readPackageVersion() {
  const pyproject = fs.readFileSync(
    path.resolve(__dirname, "pyproject.toml"),
    "utf-8",
  );
  const match = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
  if (!match) throw new Error("Could not find version in pyproject.toml");
  return match[1].replace(/\.dev\d*$/, "");
}

const csvDirectory = path.resolve(__dirname, "src/frontend/csv");
const resolvedCsvDirectory = fs.existsSync(csvDirectory)
  ? fs.realpathSync(csvDirectory)
  : csvDirectory;

export default defineConfig(async ({ command }) => {
  const productionBuild = command === "build";
  const leaderboardData = productionBuild
    ? await prepareLeaderboardData({
        root: __dirname,
        publishedOrigin:
          process.env.EUROEVAL_USE_PUBLISHED_DATA === "1" ||
          process.env.CF_PAGES === "1"
            ? "https://euroeval.com/leaderboard-data/"
            : undefined,
      })
    : null;

  return {
    plugins: [
      ...(leaderboardData ? [leaderboardData.plugin] : []),
      vue(),
      apiReference(),
      seoFiles(
        leaderboardData ? { csvDir: leaderboardData.csvDir } : undefined,
      ),
    ],
    publicDir: path.resolve(__dirname, "src/frontend/public"),
    resolve: {
      alias: {
        ...(leaderboardData
          ? {
              "@/csv": leaderboardData.csvDir,
              "@/generated": leaderboardData.generatedDir,
            }
          : {}),
        "@": path.resolve(__dirname, "src/frontend"),
      },
    },
    define: {
      __PACKAGE_VERSION__: JSON.stringify(readPackageVersion()),
    },
    server: {
      fs: {
        allow: [searchForWorkspaceRoot(process.cwd()), resolvedCsvDirectory],
      },
    },
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (!id.includes("node_modules")) return;
            // Split the heaviest deps into their own chunks so they can be
            // cached independently and not block the initial paint.
            if (id.includes("highlight.js")) return "highlight";
            if (
              id.includes("markdown-it") ||
              id.includes("entities") ||
              id.includes("linkify-it") ||
              id.includes("mdurl") ||
              id.includes("uc.micro") ||
              id.includes("punycode")
            ) {
              return "markdown";
            }
            if (
              id.includes("/vue/") ||
              id.includes("vue-router") ||
              id.includes("@vue/")
            ) {
              return "vue";
            }
            return "vendor";
          },
        },
      },
      chunkSizeWarningLimit: 1000,
    },
  };
});
