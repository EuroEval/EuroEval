import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createResultsWorkflow } from "../../.pi/extensions/euroeval-results/workflow.mjs";

function processAdapter(respond) {
  return (program, args, options) => {
    const child = new EventEmitter();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.kill = () => {};
    queueMicrotask(() => {
      const answer = respond(program, args, options);
      if (answer.error) child.emit("error", answer.error);
      else {
        if (answer.stdout) child.stdout.write(answer.stdout);
        if (answer.stderr) child.stderr.write(answer.stderr);
        child.stdout.end();
        child.stderr.end();
        child.emit("close", answer.code ?? 0, null);
      }
    });
    return child;
  };
}

async function temporaryRoot() {
  return await mkdtemp(path.join(os.tmpdir(), "euroeval-workflow-"));
}

test("harvest preview returns parsed data through the public workflow interface", async (t) => {
  const root = await temporaryRoot();
  t.after(async () => rm(root, { recursive: true, force: true }));
  const workflow = createResultsWorkflow({
    root,
    runId: "test-run",
    exec: processAdapter((program, args) => {
      assert.equal(program, "uv");
      assert.deepEqual(args, ["run", "src/scripts/harvest.py"]);
      return { stdout: '{"issues":2}\n' };
    }),
  });
  assert.deepEqual(await workflow.execute({ action: "harvest-preview" }), {
    issues: 2,
  });
});

test("harvest writes are refused while another results collection is active", async () => {
  let writeStarted = false;
  const workflow = createResultsWorkflow({
    exec: processAdapter((program) =>
      program === "pgrep"
        ? { stdout: "987 python collect_evaluation_results.py" }
        : ((writeStarted = true), { stdout: "{}" }),
    ),
  });
  await assert.rejects(workflow.execute({ action: "harvest-write" }), /active/);
  assert.equal(writeStarted, false);
});

test("unknown actions and non-public URLs fail without invoking commands", async () => {
  let calls = 0;
  const workflow = createResultsWorkflow({
    exec: () => {
      calls += 1;
      throw new Error("must not run");
    },
  });
  await assert.rejects(workflow.execute({ action: "deploy" }), /Unsupported/);
  await assert.rejects(
    workflow.execute({ action: "read-public", url: "http://127.0.0.1/" }),
    /allowlisted/,
  );
  assert.equal(calls, 0);
});

test("a changed pipeline prompt is never answered", async () => {
  let captures = 0;
  let sentKeys = 0;
  const exec = processAdapter((program, args) => {
    if (program === "bash") return {};
    if (program === "pgrep") return { code: 1 };
    if (
      program === "tmux" &&
      ["list-sessions", "has-session"].includes(args[0])
    )
      return { code: 1, stderr: "no server running" };
    if (program === "tmux" && args[0] === "capture-pane") {
      captures += 1;
      return {
        stdout:
          captures === 1
            ? "old pane output\\nExternal volunteer review complete? [y/N]: "
            : "changed pane output\\nExternal volunteer review complete? [y/N]: ",
      };
    }
    if (program === "tmux" && args[0] === "send-keys") sentKeys += 1;
    if (program === "tmux" && args[0] === "display-message")
      return { stdout: args.at(-1) === "#{pane_pid}" ? "123\\n" : "python\\n" };
    if (program === "tmux") return { stdout: "" };
    if (program === "ps")
      return { stdout: args.at(-1) === "comm=" ? "bash\\n" : "123 123\\n" };
    throw new Error(`Unexpected command ${program} ${args.join(" ")}`);
  });
  const workflow = createResultsWorkflow({ runId: "prompt-test", exec });
  const started = await workflow.execute({ action: "pipeline-start" });
  assert.equal(started.state, "waiting");
  const initiallySent = sentKeys;
  await assert.rejects(
    workflow.execute({
      action: "answer-prompt",
      prompt: started.prompt,
      prompt_token: started.prompt_token,
      answer: "no",
    }),
    /changed/,
  );
  assert.equal(sentKeys, initiallySent);
  await workflow.close();
});

test("public evidence reads use allowlisted HTTPS sources and bound returned text", async () => {
  const workflow = createResultsWorkflow({
    fetchImpl: async (url, options) => {
      assert.equal(new URL(url).hostname, "huggingface.co");
      assert.equal(options.redirect, "error");
      return { ok: true, status: 200, text: async () => "public model card" };
    },
  });
  const result = await workflow.execute({
    action: "read-public",
    url: "https://huggingface.co/org/model",
  });
  assert.equal(result.text, "public model card");
  assert.equal(new URL(result.url).protocol, "https:");
});

test("a terminal review failure is not retried after list and show", async () => {
  let decisionAttempts = 0;
  const workflow = createResultsWorkflow({
    exec: processAdapter((program, args) => {
      if (program === "uv" && args.at(-1) === "list")
        return {
          stdout: "abc123  issue=17  contributor=volunteer  language=da\n",
        };
      if (program === "uv" && args.includes("show"))
        return {
          stdout:
            "Approval plan fingerprint: abcdef0123456789abcdef0123456789\n",
        };
      if (program === "gh") return { stdout: "verified-user\n" };
      if (program === "uv" && args.includes("approve")) {
        decisionAttempts += 1;
        return { code: 1, stderr: "temporary failure" };
      }
      throw new Error(`Unexpected command ${program} ${args.join(" ")}`);
    }),
  });
  await workflow.execute({ action: "review-list" });
  const shown = await workflow.execute({
    action: "review-show",
    submission_id: "abc123",
  });
  await assert.rejects(
    workflow.execute({
      action: "review-approve",
      submission_id: "abc123",
      plan_fingerprint: shown.fingerprint,
    }),
    /uncertain/,
  );
  await assert.rejects(
    workflow.execute({
      action: "review-approve",
      submission_id: "abc123",
      plan_fingerprint: shown.fingerprint,
    }),
    /uncertain/,
  );
  assert.equal(decisionAttempts, 1);
});

test("a completed no-change run finalizes without starting a preview or notification", async (t) => {
  const root = await temporaryRoot();
  t.after(async () => rm(root, { recursive: true, force: true }));
  const stateDir = path.join(root, ".pi", "euroeval-results");
  await mkdir(stateDir, { recursive: true });
  await writeFile(
    path.join(stateDir, "collection-no-change.json"),
    JSON.stringify({
      status: "completed",
      has_new_results: false,
      newly_added_models: [],
      updated_models: [],
    }),
  );
  let externalCommands = 0;
  const workflow = createResultsWorkflow({
    root,
    runId: "no-change",
    exec: () => {
      externalCommands += 1;
      throw new Error("preview must not start");
    },
  });
  const report = await workflow.execute({ action: "finalize" });
  assert.equal(report.status, "completed");
  assert.equal(report.has_new_results, false);
  assert.equal(report.dev_server_url, undefined);
  assert.equal(externalCommands, 0);
});

test("new results start a loopback preview and send a notification with its URL", async (t) => {
  const root = await temporaryRoot();
  t.after(async () => rm(root, { recursive: true, force: true }));
  const stateDir = path.join(root, ".pi", "euroeval-results");
  await mkdir(stateDir, { recursive: true });
  await writeFile(
    path.join(stateDir, "collection-with-results.json"),
    JSON.stringify({
      status: "completed",
      has_new_results: true,
      newly_added_models: ["org/model"],
      updated_models: [],
    }),
  );
  let notifiedUrl;
  const workflow = createResultsWorkflow({
    root,
    runId: "with-results",
    exec: processAdapter((program, args) => {
      if (program === "bash") return {};
      if (program === "tmux" && args[0] === "list-sessions")
        return { code: 1, stderr: "no server running" };
      if (program === "tmux" && args[0] === "new-session") return {};
      if (program === "tmux" && args[0] === "display-message")
        return { stdout: "123\\n" };
      if (program === "tmux" || program === "terminal-notifier") {
        if (program === "terminal-notifier") notifiedUrl = args.at(-1);
        return {};
      }
      if (program === "ps") return { stdout: "bash\\n" };
      throw new Error(`Unexpected command ${program} ${args.join(" ")}`);
    }),
    fetchImpl: async (url) => ({
      ok: String(url).startsWith("http://127.0.0.1:"),
      status: 200,
    }),
  });
  const report = await workflow.execute({ action: "finalize" });
  assert.equal(report.has_new_results, true);
  assert.match(report.dev_server_url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
  assert.equal(notifiedUrl, report.dev_server_url);
});

test("finalization refuses a missing or unsuccessful per-run collector report", async (t) => {
  const root = await temporaryRoot();
  t.after(async () => rm(root, { recursive: true, force: true }));
  const workflow = createResultsWorkflow({ root, runId: "test-run" });
  await assert.rejects(
    workflow.execute({ action: "finalize" }),
    /successful collection report/,
  );
});

test("closed workflows reject subsequent actions", async () => {
  const workflow = createResultsWorkflow();
  await workflow.close();
  await assert.rejects(workflow.execute({ action: "report" }), /closed/);
});
