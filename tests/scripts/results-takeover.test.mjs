import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createResultsWorkflow } from "../../.pi/extensions/euroeval-results/workflow.mjs";

const ROOT = process.cwd();
const PID_ROWS = [
  "100 1 100 400 ttys009 Wed Dec  2 15:31:06 2026 /bin/zsh",
  "400 100 400 400 ttys009 Wed Dec  2 15:31:06 2026 make leaderboards",
  "401 400 400 400 ttys009 Wed Dec  2 15:31:06 2026 uv run python src/scripts/collect_evaluation_results.py",
  "402 401 400 400 ttys009 Wed Dec  2 15:31:06 2026 /venv/bin/python src/scripts/collect_evaluation_results.py",
].join("\n") + "\n";
const PROMPT = "Review volunteer submissions before continuing with leaderboard generation? [y/N]: ";

function fixture(respond) {
  return (program, args, options) => {
    const child = new EventEmitter();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.kill = () => {};
    queueMicrotask(async () => {
      try {
        const result = await respond(program, args, options);
        if (result.stdout) child.stdout.write(result.stdout);
        if (result.stderr) child.stderr.write(result.stderr);
        child.stdout.end();
        child.stderr.end();
        child.emit("close", result.code ?? 0, null);
      } catch (error) {
        child.emit("error", error);
      }
    });
    return child;
  };
}

async function runTakeover({ prompt = PROMPT, changedAfterSend = false, leftoverWriter = false, collecting = false } = {}) {
  const root = await mkdtemp(join(tmpdir(), "results-takeover-"));
  const keystrokes = [];
  let paneReads = 0;
  let psReads = 0;
  let canceled = false;
  const workflow = createResultsWorkflow({
    root: ROOT,
    stateDir: root,
    runId: "takeover-test",
    exec: fixture((program, args) => {
      if (program === "pgrep") return { stdout: "500 make leaderboards\n501 uv run python src/scripts/collect_evaluation_results.py\n" };
      if (program === "uv") return { stdout: collecting ? '{"pipelines":[{"status":"running"}]}' : '{"pipelines":[]}\n' };
      if (program === "tmux" && args[0] === "list-panes")
        return { stdout: `%7|${ROOT}|100|/dev/ttys009\n` };
      if (program === "ps") {
        psReads += 1;
        if (canceled && leftoverWriter)
          return { stdout: `${PID_ROWS}403 401 400 400 ttys009 Wed Dec  2 15:31:06 2026 writer\n` };
        if (canceled) return { stdout: `100 1 100 100 ttys009 Wed Dec  2 15:31:06 2026 /bin/zsh\n` };
        if (changedAfterSend && psReads > 1) return { stdout: PID_ROWS.replace("15:31:06", "15:32:06") };
        return { stdout: PID_ROWS };
      }
      if (program === "tmux" && args[0] === "display-message") {
        paneReads += 1;
        return { stdout: `0|${PROMPT.length}|${ROOT}|100|/dev/ttys009\n` };
      }
      if (program === "tmux" && args[0] === "capture-pane")
        return { stdout: paneReads === 1 ? `${PROMPT}\n` : `${prompt}\n` };
      if (program === "tmux" && args[0] === "send-keys") {
        keystrokes.push(args.at(-1));
        canceled = true;
        return { stdout: "" };
      }
      throw new Error(`Unexpected command: ${program} ${args.join(" ")}`);
    }),
  });
  try {
    let result;
    try {
      result = await workflow.execute({ action: "pipeline-prepare" });
    } catch (error) {
      result = { error };
    }
    return { result, keystrokes };
  } finally {
    await workflow.close();
    await rm(root, { recursive: true, force: true });
  }
}

test("verified legacy preflight prompt is interrupted and pipeline preparation succeeds", async () => {
  const { result, keystrokes } = await runTakeover();
  assert.deepEqual(keystrokes, ["C-c"]);
  assert.equal(result.prepared, true);
});

test("changed preflight prompt blocks takeover without terminal input", async () => {
  const { result, keystrokes } = await runTakeover({ prompt: "Different question? [y/N]: " });
  assert.deepEqual(keystrokes, []);
  assert.ok(result.error);
});

test("changed process start time blocks takeover without terminal input", async () => {
  const { result, keystrokes } = await runTakeover({ changedAfterSend: true });
  assert.deepEqual(keystrokes, []);
  assert.ok(result.error);
});

test("remaining writer in the legacy process group blocks takeover", async () => {
  const { result, keystrokes } = await runTakeover({ leftoverWriter: true });
  assert.deepEqual(keystrokes, ["C-c"]);
  assert.ok(result.error);
});

test("genuine result collection is never interrupted", async () => {
  const { result, keystrokes } = await runTakeover({ collecting: true });
  assert.deepEqual(keystrokes, []);
  assert.ok(result.error);
});

test("instrumented active collection is adopted without terminal input", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "results-adoption-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const instance = "0123456789abcdef0123456789abcdef";
  const record = {
    instance_id: instance,
    repo_root: ROOT,
    phase: "collecting",
    local_only: false,
    owner_run_id: null,
    pid: 501,
    supervisor_pid: 500,
    process_start: "collector-start",
    supervisor_start: "supervisor-start",
    pgid: 400,
  };
  let processRows = [
    "100 1 100 400 ttys009 Wed Dec  2 15:31:06 2026 /bin/zsh",
    "400 100 400 400 ttys009 Wed Dec  2 15:31:06 2026 make leaderboards",
    "499 400 400 400 ttys009 Wed Dec  2 15:31:06 2026 uv run python -m leaderboards.collection_runtime",
    "500 499 400 400 ttys009 Wed Dec  2 15:31:06 2026 supervisor",
    "501 500 400 400 ttys009 Wed Dec  2 15:31:06 2026 python src/scripts/collect_evaluation_results.py",
  ].join("\n") + "\n";
  const calls = [];
  let metadataActive = false;
  let exitDuringCapture = false;
  const metadataPrompt = "Is 'org/model' commercially licensed? (https://hf.co/org/model) [y/n] ";
  const workflow = createResultsWorkflow({
    root: ROOT,
    stateDir: root,
    runId: "fixture",
    exec: fixture((program, args) => {
      calls.push([program, args]);
      if (program === "pgrep" && !processRows) return { code: 1 };
      if (program === "pgrep")
        return { stdout: "500 make leaderboards\n501 uv run python src/scripts/collect_evaluation_results.py\n" };
      if (program === "ps") return { stdout: processRows };
      if (program === "uv" && args.includes("src/scripts/harvest.py")) return { stdout: '{"ok":true}' };
      if (program === "uv" && args.includes("excluded-models")) return { stdout: "[]" };
      if (program === "uv" && args.at(-1) === "list") return { stdout: "Pending volunteer submissions:\nNo pending volunteer submissions found.\n" };
      if (program === "uv" && args.includes("leaderboards.collection_runtime")) {
        if (args.includes("inspect")) return { stdout: JSON.stringify({ pipelines: [record] }) };
        Object.assign(record, { local_only: true, owner_run_id: "fixture", owner_pid: process.pid, owner_start: "worker-start", live: true, consumed_manual_models: [] });
        return { stdout: JSON.stringify({ adopted: true, pipeline: record }) };
      }
      if (program === "tmux" && args[0] === "list-panes") return { stdout: metadataActive ? "%7|" + ROOT + "|100|/dev/ttys009\n" : "" };
      if (program === "tmux" && args[0] === "display-message") return { stdout: "0|" + metadataPrompt.length + "|" + ROOT + "|100|/dev/ttys009\n" };
      if (program === "tmux" && args[0] === "capture-pane") {
        if (exitDuringCapture && args.includes("-J")) Object.assign(record, { exited: true, live: false, exit_code: 0, phase: "completed", report: { status: "completed" } });
        return { stdout: metadataPrompt + "\n" };
      }
      throw new Error(`Unexpected command: ${program} ${args.join(" ")}`);
    }),
  });
  try {
    const result = await workflow.execute({ action: "pipeline-prepare" });
    assert.equal(result.prepared, true);
    assert.equal(result.adopted, true);
    assert.equal(result.pipeline.pid, 501);
    assert.equal(result.pipeline.supervisor_pid, 500);
    assert.equal(result.pipeline.local_only, true);
    assert.equal((await workflow.execute({ action: "pipeline-inspect" })).state, "running");
    await workflow.execute({ action: "review-list" });
    await assert.rejects(workflow.execute({ action: "harvest-write" }), /remain|deferred/);
    await assert.rejects(workflow.execute({ action: "review-approve", submission_id: "pending" }), /remain|deferred/);
    metadataActive = true;
    record.tty = "/dev/ttys009";
    const waiting = await workflow.execute({ action: "pipeline-inspect" });
    assert.equal(waiting.state, "waiting");
    exitDuringCapture = true;
    await assert.rejects(workflow.execute({ action: "answer-prompt", prompt: waiting.prompt, prompt_token: waiting.prompt_token, answer: "yes" }), /changed/);
    Object.assign(record, { exited: false, live: true, exit_code: null, phase: "collecting" });
    delete record.tty;
    metadataActive = false;
    exitDuringCapture = false;
    record.owner_run_id = "changed-owner";
    await assert.rejects(workflow.execute({ action: "pipeline-inspect" }), /identity|owner/);
    record.owner_run_id = "fixture";
    record.exited = true;
    record.exit_code = 7;
    record.phase = "failed";
    record.report = { status: "completed", has_new_results: false };
    processRows = "";
    await assert.rejects(workflow.execute({ action: "finalize" }), /not exited successfully/);
    record.exit_code = 0;
    record.phase = "completed";
    await workflow.execute({ action: "harvest-write" });
    await assert.rejects(workflow.execute({ action: "finalize" }), /new successful serialized collection/);
    assert.equal(calls.some(([program, args]) => program === "tmux" && args[0] === "send-keys"), false);
  } finally {
    await workflow.close();
  }
});
