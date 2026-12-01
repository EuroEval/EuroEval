import { spawn } from "node:child_process";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../../..", import.meta.url));
const reportPath = fileURLToPath(new URL("../../euroeval-results/report.json", import.meta.url));

/** Create the fixed-action adapter exposed to the unattended worker. */
export function createResultsWorkflow({ exec = spawn } = {}) {
  let closed = false;
  return {
    async execute(action, signal) {
      if (closed) throw new Error("Workflow is closed.");
      if (signal?.aborted) throw new Error("Workflow action was cancelled.");
      if (action === "report") {
        try { return await readFile(reportPath, "utf8"); }
        catch { return JSON.stringify({ status: "running", has_new_results: false, newly_added_models: [], updated_models: [] }); }
      }
      if (!["harvest-preview", "harvest-write"].includes(action)) {
        throw new Error("Unsupported EuroEval workflow action.");
      }
      const args = ["run", "src/scripts/harvest.py"];
      if (action === "harvest-write") args.push("--write");
      const child = exec("uv", args, { cwd: root, signal, encoding: "utf8" });
      return new Promise((resolve, reject) => {
        let stdout = "";
        let stderr = "";
        child.stdout?.on("data", (part) => { stdout += part; });
        child.stderr?.on("data", (part) => { stderr += part; });
        child.once("error", reject);
        child.once("close", (code) => {
          const text = (stdout || stderr).slice(0, 12000);
          if (code !== 0) reject(new Error(text || "Harvester failed."));
          else resolve(text || "No report.");
        });
      });
    },
    close() { closed = true; },
  };
}
