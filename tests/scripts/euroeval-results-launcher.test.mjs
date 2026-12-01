import assert from "node:assert/strict";
import { chmodSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawn, spawnSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";

const source = fileURLToPath(new URL("../../.pi/extensions/euroeval-results/run.mjs", import.meta.url));
const temporary = [];

function fixture() {
  const root = mkdtempSync(join(tmpdir(), "euroeval-launcher-"));
  temporary.push(root);
  mkdirSync(join(root, ".pi/extensions/euroeval-results"), { recursive: true });
  mkdirSync(join(root, ".pi/euroeval-results"), { recursive: true });
  copyFileSync(source, join(root, ".pi/extensions/euroeval-results/run.mjs"));
  return root;
}

function executable(bin, name, contents) {
  mkdirSync(bin, { recursive: true });
  const path = join(bin, name);
  writeFileSync(path, contents, { mode: 0o700 });
  chmodSync(path, 0o700);
  return bin;
}

function invoke(root, args = [], env = {}) {
  return spawnSync(process.execPath, [join(root, ".pi/extensions/euroeval-results/run.mjs"), ...args], {
    cwd: root,
    encoding: "utf8",
    env: { ...process.env, PATH: `${env.path ?? ""}:${process.env.PATH}`, ...env.values },
    timeout: 15_000,
  });
}

function stickyNotifier(bin) {
  executable(bin, "terminal-notifier", "#!/bin/sh\nprintf 'authorization authorized\\nalerts enabled\\nalert style alerts (stay until dismissed)\\n'\n");
}

function fakePi(bin, script) {
  stickyNotifier(bin);
  executable(bin, "pi", `#!/bin/sh\n${script}\n`);
  executable(bin, "pgrep", "#!/bin/sh\nexit 1\n");
}

test.after(() => {
  for (const root of temporary) rmSync(root, { recursive: true, force: true });
});

test("accepts only a completed report for the current run after a successful worker exit", () => {
  const root = fixture();
  const bin = join(root, "bin");
  mkdirSync(bin);
  fakePi(bin, `echo "$@"; node -e 'const fs=require("fs"); fs.writeFileSync(".pi/euroeval-results/report.json", JSON.stringify({status:"completed",run_id:process.env.EUROEVAL_RESULTS_RUN_ID,has_new_results:true,newly_added_models:["org/new"],updated_models:[],findings:["reviewed"],dev_server_url:"http://127.0.0.1:4173/"}))'`);
  const result = invoke(root, ["--model", "test/model"], { path: bin });
  assert.equal(result.status, 0, result.stderr);
  const report = JSON.parse(result.stdout);
  assert.equal(report.status, "completed");
  assert.ok(report.run_id);
  assert.deepEqual(report.newly_added_models, ["org/new"]);
  const log = readdirSync(join(root, ".pi/euroeval-results")).find((name) => name.endsWith(".log"));
  assert.match(readFileSync(join(root, ".pi/euroeval-results", log), "utf8"), /--model test\/model/);
});

test("does not accept stale completion when worker exits without writing this run report", () => {
  const root = fixture();
  const state = join(root, ".pi/euroeval-results");
  writeFileSync(join(state, "report.json"), JSON.stringify({ status: "completed", run_id: "old-run" }));
  const bin = join(root, "bin");
  mkdirSync(bin);
  fakePi(bin, "exit 0");
  const result = invoke(root, [], { path: bin });
  assert.equal(result.status, 1);
  const report = JSON.parse(readFileSync(join(state, "report.json"), "utf8"));
  assert.equal(report.status, "failed");
  assert.notEqual(report.run_id, "old-run");
});

test("cleans its lock and writes a failed report when the worker cannot spawn", () => {
  const root = fixture();
  const bin = join(root, "bin");
  executable(bin, "pgrep", "#!/bin/sh\nexit 1\n");
  stickyNotifier(bin);
  const result = invoke(root, [], { path: bin, values: { PATH: bin } });
  assert.equal(result.status, 1);
  assert.match(result.stdout, /failed/);
  assert.equal(readdirSync(join(root, ".pi/euroeval-results")).includes("run.lock"), false);
});

test("rejects a duplicate invocation while the first worker holds the lock", async () => {
  const root = fixture();
  const bin = join(root, "bin");
  mkdirSync(bin);
  fakePi(bin, "sleep 2\nexit 0");
  const first = spawn(process.execPath, [join(root, ".pi/extensions/euroeval-results/run.mjs")], {
    cwd: root,
    env: { ...process.env, PATH: `${bin}:${process.env.PATH}` },
  });
  const state = join(root, ".pi/euroeval-results/run.lock");
  const deadline = Date.now() + 5000;
  while (!existsSync(state) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
  assert.ok(existsSync(state), "first run acquired its lock");
  const second = invoke(root, [], { path: bin });
  assert.equal(second.status, 2);
  await new Promise((resolve, reject) => {
    first.once("error", reject);
    first.once("exit", resolve);
  });
});

test("interruption is reported as blocked and releases only the owned lock", async () => {
  const root = fixture();
  const bin = join(root, "bin");
  mkdirSync(bin);
  fakePi(bin, "sleep 30");
  const runner = spawn(process.execPath, [join(root, ".pi/extensions/euroeval-results/run.mjs")], {
    cwd: root,
    env: { ...process.env, PATH: `${bin}:${process.env.PATH}` },
  });
  const lock = join(root, ".pi/euroeval-results/run.lock");
  const deadline = Date.now() + 5000;
  while (!existsSync(lock) && Date.now() < deadline) await new Promise((resolve) => setTimeout(resolve, 20));
  assert.ok(existsSync(lock), "worker run acquired its lock");
  await new Promise((resolve) => setTimeout(resolve, 100));
  runner.kill("SIGTERM");
  const exitCode = await new Promise((resolve, reject) => {
    runner.once("error", reject);
    runner.once("exit", resolve);
  });
  assert.equal(exitCode, 130);
  const report = JSON.parse(readFileSync(join(root, ".pi/euroeval-results/report.json"), "utf8"));
  assert.equal(report.status, "blocked");
  assert.equal(existsSync(lock), false);
});

test("install is idempotent, preserves existing entries, and refuses worktrees", () => {
  const root = fixture();
  spawnSync("git", ["init", "-q"], { cwd: root });
  const bin = join(root, "bin");
  executable(bin, "which", `#!/bin/sh\ncase "$1" in crontab|pi) echo "${bin}/$1";; *) exit 1;; esac\n`);
  const cronState = join(root, "crontab.txt");
  executable(bin, "crontab", `#!/bin/sh\nif [ "$1" = -l ]; then [ -f "$CRON_STATE" ] && cat "$CRON_STATE" || { echo 'no crontab for user' >&2; exit 1; }; else cat > "$CRON_STATE"; fi\n`);
  executable(bin, "pi", "#!/bin/sh\nexit 0\n");
  writeFileSync(cronState, "15 8 * * * daily-digest\n");
  stickyNotifier(bin);
  const values = { CRON_STATE: cronState };
  const first = invoke(root, ["--install-cron"], { path: bin, values });
  assert.equal(first.status, 0, first.stderr);
  const installed = readFileSync(cronState, "utf8");
  assert.match(installed, /daily-digest/);
  assert.equal((installed.match(/# euroeval-results-daily/g) ?? []).length, 1);
  const second = invoke(root, ["--install-cron"], { path: bin, values });
  assert.equal(second.status, 0, second.stderr);
  assert.equal(readFileSync(cronState, "utf8"), installed);

  const worktreeParent = fixture();
  spawnSync("git", ["init", "-q"], { cwd: worktreeParent });
  writeFileSync(join(worktreeParent, "seed"), "seed");
  spawnSync("git", ["add", "seed"], { cwd: worktreeParent });
  spawnSync("git", ["-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-qm", "seed"], { cwd: worktreeParent });
  const worktree = join(worktreeParent, "worktree");
  spawnSync("git", ["worktree", "add", "-q", "-b", "test-worktree", worktree], { cwd: worktreeParent });
  mkdirSync(join(worktree, ".pi/extensions/euroeval-results"), { recursive: true });
  copyFileSync(source, join(worktree, ".pi/extensions/euroeval-results/run.mjs"));
  const refused = invoke(worktree, ["--install-cron"], { path: bin, values });
  assert.equal(refused.status, 2);
  assert.match(refused.stderr, /worktree/);
});
