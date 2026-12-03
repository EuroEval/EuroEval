import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import {
  mkdir,
  mkdtemp,
  readFile,
  rm,
  symlink,
  writeFile,
} from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createResultsWorkflow } from "../../.pi/extensions/euroeval-results/workflow.mjs";

const EXTERNAL = "External volunteer review complete? [y/N]: ";
const FINGERPRINT = "abcdef0123456789abcdef0123456789";
const EVIDENCE =
  "Canonical org/base on dataset/test/zero-shot agrees; https://huggingface.co/org/base validates revision and provenance.";

function processAdapter(respond) {
  return (program, args, options) => {
    const child = new EventEmitter();
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.kill = () => {};
    queueMicrotask(async () => {
      try {
        const answer = await respond(program, args, options);
        if (answer.error) throw answer.error;
        if (answer.stdout) child.stdout.write(answer.stdout);
        if (answer.stderr) child.stderr.write(answer.stderr);
        child.stdout.end();
        child.stderr.end();
        child.emit("close", answer.code ?? 0, null);
      } catch (error) {
        child.emit("error", error);
      }
    });
    return child;
  };
}

async function temporaryRoot(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), "euroeval-workflow-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

/** Model the external terminal contract, including shell and foreground-child groups. */
async function terminalFixture(
  t,
  {
    prompts = [EXTERNAL],
    collection,
    review,
    launchRace = false,
    autoComplete = true,
    alertStyle = "alerts (stay until dismissed)",
  } = {},
) {
  const root = await temporaryRoot(t);
  const stateDir = path.join(root, "state");
  const runId = "fixture";
  const sessions = new Map();
  const terminal = {
    answers: [],
    keystrokes: [],
    markerStolen: false,
    launches: 0,
    harvestWrites: 0,
    harvestArgs: [],
    notifications: [],
    prompts: [...prompts],
    returnOnCapture: false,
    keepWriterAfterInterrupt: false,
    idleCaptures: launchRace ? 1 : 0,
    output: "",
    state: "idle",
    async complete(
      exitCode = 0,
      report = collection ?? {
        status: "completed",
        has_new_results: false,
        newly_added_models: [],
        updated_models: [],
      },
    ) {
      await mkdir(stateDir, { recursive: true });
      await writeFile(
        path.join(stateDir, `collection-${runId}.json`),
        JSON.stringify(report),
      );
      terminal.state = "idle";
      terminal.output += `\n${terminal.exitMarker}:${exitCode}\nfixture$ `;
    },
  };
  function pane(args) {
    const targetIndex =
      args.indexOf("-t") >= 0 ? args.indexOf("-t") : args.indexOf("-pt");
    const target = targetIndex >= 0 ? args[targetIndex + 1] : null;
    return sessions.get(target?.replace(/:0\.0$/, ""));
  }
  const exec = processAdapter(async (program, args) => {
    if (program === "uv" && args.includes("leaderboards.collection_runtime")) return { stdout: '{"pipelines":[]}' };
    if (program === "bash") return {}; // Detached idle watcher, not a pane child.
    if (program === "pgrep") {
      if (args[0] === "-P")
        return terminal.state === "idle" ? { code: 1 } : { stdout: "2001\n" };
      return terminal.state === "foreground"
        ? { stdout: "2001 make leaderboards\n" }
        : { code: 1 };
    }
    if (program === "ps") {
      if (args.at(-1) === "comm=" && !args.includes("pgid="))
        return { stdout: "bash\n" };
      const formats = args.flatMap((arg, index) =>
        arg === "-o" ? [args[index + 1]] : [],
      );
      if (formats.join(",") !== "pgid=,tpgid=,comm=")
        return { code: 1, stderr: "unsupported ps format\n" };
      return {
        stdout: `1001 ${terminal.state === "foreground" ? "2001" : "1001"} bash\n`,
      };
    }
    if (program === "tmux") {
      const operation = args[0];
      if (operation === "list-sessions")
        return sessions.size
          ? { stdout: [...sessions.keys()].join("\n") + "\n" }
          : { code: 1, stderr: "no server running\n" };
      if (operation === "has-session")
        return pane(args) ? {} : { code: 1, stderr: "can't find session\n" };
      if (operation === "new-session") {
        assert.equal(args.length, args.indexOf("-c") + 2);
        sessions.set(args[args.indexOf("-s") + 1], { marker: "", literal: "" });
        return { stdout: "$1\n" };
      }
      const current = pane(args);
      if (!current) return { code: 1, stderr: "can't find session\n" };
      if (operation === "set-option") {
        current.marker = args.at(-1);
        return {};
      }
      if (operation === "show-option")
        return {
          stdout: `${terminal.markerStolen ? "different-owner" : current.marker}\n`,
        };
      if (operation === "display-message")
        return {
          stdout:
            args.at(-1) === "#{pane_pid}"
              ? "1001\n"
              : `${terminal.state === "foreground" ? "make" : "bash"}\n`,
        };
      if (operation === "capture-pane") {
        if (terminal.returnOnCapture) {
          terminal.state = "idle";
          terminal.returnOnCapture = false;
        }
        if (terminal.idleCaptures > 0) {
          terminal.idleCaptures--;
          terminal.startOnNextCapture = true;
          return { stdout: `old scrollback\n${EXTERNAL}\nfixture$ \n\n` };
        }
        if (terminal.startOnNextCapture) {
          terminal.startOnNextCapture = false;
          terminal.state = "foreground";
        }
        return { stdout: `${terminal.output}\n\n` };
      }
      if (operation === "send-keys") {
        terminal.keystrokes.push(args.at(-1));
        if (args.includes("-l")) {
          current.literal = args.at(-1);
          return {};
        }
        if (args.at(-1) === "C-c") {
          terminal.state = terminal.keepWriterAfterInterrupt
            ? "writer"
            : "idle";
          terminal.output += "^C\nfixture$ ";
          return {};
        }
        if (args.at(-1) === "Enter") {
          if (current.literal.includes("make leaderboards")) {
            terminal.launches++;
            terminal.exitMarker = current.literal.match(
              /EUROEVAL_EXIT_[a-f0-9]+/,
            )?.[0];
            if (!terminal.exitMarker)
              throw new Error(
                "Shell command has no exit-status transport marker",
              );
            terminal.state = terminal.idleCaptures ? "idle" : "foreground";
            terminal.output = `old scrollback\n${EXTERNAL}y\ncollection running\n${terminal.prompts.shift() ?? "Working..."}`;
          } else if (current.literal.startsWith("pnpm run dev")) {
            return {};
          } else {
            terminal.answers.push(current.literal);
            terminal.output += `${current.literal}\n`;
            if (terminal.prompts.length)
              terminal.output += terminal.prompts.shift();
            else if (autoComplete) await terminal.complete();
          }
          current.literal = "";
          return {};
        }
      }
      if (operation === "kill-session") return {};
    }
    if (program === "uv" && args.includes("src/scripts/harvest.py")) {
      terminal.harvestArgs = [...args];
      if (args.includes("--write")) terminal.harvestWrites++;
      return { stdout: '{"ok":true}\n' };
    }
    if (review && (program === "uv" || program === "gh"))
      return review(program, args);
    if (program === "uv" && args.includes("excluded-models"))
      return { stdout: "[]\n" };
    if (program === "uv" && args.at(-1) === "list")
      return {
        stderr:
          "Pending volunteer submissions:\nNo pending volunteer submissions found.\n",
      };
    if (program === "terminal-notifier") {
      if (args[0] === "-diagnose") return { stdout: `authorization authorized\nalerts enabled\nalert style ${alertStyle}\n` };
      terminal.notifications.push(args.at(-1));
      return {};
    }
    throw new Error(`Unexpected external command ${program} ${args.join(" ")}`);
  });
  const workflow = createResultsWorkflow({
    root,
    stateDir,
    runId,
    exec,
    fetchImpl: async (url) =>
      new Response("preview", {
        status: String(url).startsWith("http://127.0.0.1:") ? 200 : 403,
      }),
  });
  t.after(() => workflow.close());
  await workflow.execute({ action: "pipeline-prepare" });
  return { workflow, terminal, root, stateDir };
}

async function answer(workflow, current, value) {
  return workflow.execute({
    action: "answer-prompt",
    prompt: current.prompt,
    prompt_token: current.prompt_token,
    answer: value,
  });
}

function reviewCommands({
  fail = false,
  changePlan = false,
  omitModel = false,
  rejectedModels = [],
} = {}) {
  const effects = { decisions: [], shows: 0 };
  return {
    effects,
    respond(program, args) {
      if (program === "gh") return { stdout: "verified-user\n" };
      if (args.includes("excluded-models"))
        return { stdout: `${JSON.stringify(rejectedModels)}\n` };
      if (args.at(-1) === "list")
        return {
          stderr:
            "Pending volunteer submissions:\nabc123  issue=17  contributor=volunteer  language=da\nother456  issue=18  contributor=another  language=da\n",
        };
      if (args.includes("show")) {
        effects.shows++;
        const fingerprint =
          changePlan && effects.shows > 1
            ? "1234567890abcdef1234567890abcdef"
            : FINGERPRINT;
        return {
          stderr: `Submission: ${args[args.indexOf("show") + 1]}\n${omitModel ? "" : "Model: org/model@revision-a\n"}Model revision: revision-a\nProvenance: manifest validated\nRecord ('org/model', 'dataset', False, False) sha256=${"a".repeat(64)}\nApproval plan fingerprint: ${fingerprint}\n`,
        };
      }
      if (args.includes("approve") || args.includes("reject")) {
        const action = args.includes("approve") ? "approve" : "reject";
        if (
          args[args.indexOf("--reviewer") + 1] !== "verified-user" ||
          !args.includes("--reason") ||
          (action === "approve" &&
            args[args.indexOf("--plan-fingerprint") + 1] !== FINGERPRINT)
        )
          return {
            code: 1,
            stderr:
              "Review failed: missing reviewer, reason or matching plan\n",
          };
        effects.decisions.push({
          action,
          submission: args[args.indexOf(action) + 1],
          reasons: args.flatMap((arg, index) =>
            arg === "--reason" ? [args[index + 1]] : [],
          ),
        });
        return fail
          ? {
              code: 1,
              stderr: "Review failed: publication transport interrupted\n",
            }
          : {};
      }
      throw new Error("Unsupported review command");
    },
  };
}

test("a fresh workflow excludes a durably rejected model from comment harvest", async (t) => {
  const root = await temporaryRoot(t);
  let harvestArgs;
  const workflow = createResultsWorkflow({
    root,
    runId: null,
    exec: processAdapter((program, args) => {
      if (program === "uv" && args.includes("excluded-models"))
        return { stdout: '["org/model@revision"]\n' };
      if (program === "uv" && args.at(-1) === "list")
        return {
          stderr:
            "Pending volunteer submissions:\nNo pending volunteer submissions found.\n",
        };
      if (program === "uv" && args.includes("src/scripts/harvest.py")) {
        harvestArgs = args;
        return { stdout: '{"ok":true}\n' };
      }
      throw new Error(`Unexpected external command ${program} ${args.join(" ")}`);
    }),
  });

  await workflow.execute({ action: "review-list" });
  await workflow.execute({ action: "harvest-preview" });

  assert.ok(harvestArgs.includes("--exclude-models"));
  assert.ok(harvestArgs.includes("org/model"));
});

test("harvest returns complete JSON, and structured failures remain recorded even with exit zero", async (t) => {
  const root = await temporaryRoot(t);
  const workflow = createResultsWorkflow({
    root,
    exec: processAdapter((_program, args) => args.includes("excluded-models") ? ({ stdout: "[]" }) : ({
      stdout: JSON.stringify({
        ok: true,
        issues: 2,
        padding: "x".repeat(15000),
      }),
    })),
  });
  assert.equal(
    (await workflow.execute({ action: "harvest-preview" })).padding.length,
    15000,
  );
  const failed = createResultsWorkflow({
    root,
    exec: processAdapter((_program, args) => args.includes("excluded-models") ? ({ stdout: "[]" }) : ({
      stdout: '{"ok":false,"errors":[{"issue":17,"error":"invalid result"}]}',
    })),
  });
  await assert.rejects(
    failed.execute({ action: "harvest-preview" }),
    /Harvester reported failure/,
  );
  const report = await failed.execute({ action: "report" });
  assert.equal(report.status, "blocked");
  assert.ok(
    report.findings.some((finding) => finding.includes("invalid result")),
  );
});

test("machine output overflow fails explicitly instead of parsing a truncated list or JSON", async () => {
  const workflow = createResultsWorkflow({
    runId: null,
    exec: processAdapter(() => ({ stdout: "x".repeat(2_000_001) })),
  });
  await assert.rejects(
    workflow.execute({ action: "harvest-preview" }),
    /transport limit/,
  );
  await assert.rejects(
    workflow.execute({ action: "review-list" }),
    /transport limit/,
  );
});

test("harvest writes never start alongside an unrelated collection", async () => {
  let writes = 0;
  const workflow = createResultsWorkflow({
    runId: null,
    exec: processAdapter((program, args) =>
      args.includes("excluded-models") ? { stdout: "[]" } : program === "pgrep"
        ? { stdout: "987 python collect_evaluation_results.py\n" }
        : (writes++, { stdout: "{}" }),
    ),
  });
  await assert.rejects(workflow.execute({ action: "harvest-write" }), /active/);
  assert.equal(writes, 0);
});

test("the latest metadata prompt is answered in a verified foreground child, not an old review prompt", async (t) => {
  const prompts = [
    EXTERNAL,
    "\u001b[33mIs 'org/model' commercially licensed? (https://hf.co/org/model) [y/n] \u001b[0m",
    "Was 'org/model' trained from scratch?  (https://hf.co/org/model) [y/n] ",
    "What is the generative type of 'org/model'? (https://hf.co/org/model) [0=null, 1=base, 2=instruction_tuned, 3=reasoning] ",
    "Could not find a URL for model org/model. Do you want to remove it from the results? (y/n): ",
    "Remove org/model from the leaderboards due to the canary result? [Y/n] ",
    "Core model list is 90 days old. Refresh now? [y/N]: ",
  ];
  const { workflow, terminal } = await terminalFixture(t, {
    prompts,
    launchRace: true,
  });
  let current = await workflow.execute({ action: "pipeline-start" });
  assert.equal(current.prompt_kind, "external-review");
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  current = await workflow.execute({ action: "pipeline-inspect" });
  assert.equal(current.prompt_kind, "commercial-license");
  for (const [kind, value] of [
    ["commercial-license", "yes"],
    ["trained-from-scratch", "no"],
    ["generative-type", "instruction_tuned"],
    ["missing-url-removal", "no"],
    ["canary-removal", "yes"],
    ["core-model-update", "no"],
  ]) {
    assert.equal(current.state, "waiting");
    assert.equal(current.prompt_kind, kind);
    await answer(workflow, current, value);
    current = await workflow.execute({ action: "pipeline-inspect" });
  }
  assert.equal(current.state, "completed");
  assert.deepEqual(terminal.answers, ["y", "y", "n", "2", "n", "y", "n"]);
});

test("changed output, unknown prompts and a returned shell never receive response keystrokes", async (t) => {
  const { workflow, terminal } = await terminalFixture(t);
  const current = await workflow.execute({ action: "pipeline-start" });
  const initiallyTyped = terminal.keystrokes.length;
  terminal.output = `new evidence\n${terminal.output}`;
  await assert.rejects(answer(workflow, current, "no"), /changed/);
  const refreshed = await workflow.execute({ action: "pipeline-inspect" });
  terminal.returnOnCapture = true; // Shell returns between observation and response.
  await assert.rejects(
    answer(workflow, refreshed, "no"),
    /changed|shell returned/,
  );
  assert.equal(
    (await workflow.execute({ action: "pipeline-inspect" })).state,
    "idle",
  );
  terminal.state = "foreground";
  terminal.output += "\nDelete unrelated archive? [y/N]: ";
  const unknown = await workflow.execute({ action: "pipeline-inspect" });
  assert.equal(unknown.state, "blocked");
  await assert.rejects(answer(workflow, unknown, "yes"), /changed/);
  assert.deepEqual(terminal.answers, []);
  assert.equal(terminal.keystrokes.length, initiallyTyped);
});

test("Ctrl-C is not treated as stopped while the shell still has writer children", async (t) => {
  const { workflow, terminal } = await terminalFixture(t);
  await workflow.execute({ action: "pipeline-start" });
  terminal.keepWriterAfterInterrupt = true;
  await assert.rejects(
    workflow.execute({ action: "pipeline-stop-paused" }),
    /writer children remain/,
  );
  await assert.rejects(
    workflow.execute({ action: "harvest-write" }),
    /writer children/,
  );
  await assert.rejects(
    workflow.execute({ action: "pipeline-start" }),
    /not idle|writer children/,
  );
  assert.equal(terminal.harvestWrites, 0);
  assert.equal(terminal.launches, 1);
});

test("stopping a paused pipeline permits harvesting only after the foreground and children are gone", async (t) => {
  const { workflow, terminal } = await terminalFixture(t);
  await workflow.execute({ action: "pipeline-start" });
  assert.equal(
    (await workflow.execute({ action: "pipeline-stop-paused" })).state,
    "stopped-paused",
  );
  assert.equal((await workflow.execute({ action: "harvest-write" })).ok, true);
  assert.equal(terminal.harvestWrites, 1);
});

test("changed ownership markers block responses and cancellation", async (t) => {
  const { workflow, terminal } = await terminalFixture(t);
  const current = await workflow.execute({ action: "pipeline-start" });
  const initiallyTyped = terminal.keystrokes.length;
  terminal.markerStolen = true;
  await assert.rejects(answer(workflow, current, "no"), /ownership marker/);
  await workflow.close();
  assert.equal(terminal.keystrokes.length, initiallyTyped);
});

test("review list consumes real stderr logging without dropping early IDs in a long list", async (t) => {
  const root = await temporaryRoot(t);
  const ids = Array.from({ length: 600 }, (_, index) => `submission-${index}`);
  const workflow = createResultsWorkflow({
    root,
    exec: processAdapter((_program, args) => args.includes("excluded-models") ? ({ stdout: "[]" }) : ({
      stderr:
        "Pending volunteer submissions:\n" +
        ids
          .map((id) => `${id}  issue=17  contributor=volunteer  language=da`)
          .join("\n") +
        "\n",
    })),
  });
  assert.deepEqual(
    (await workflow.execute({ action: "review-list" })).submission_ids,
    ids,
  );
});

test(
  "rejected and pending models are excluded while canonical pipeline continuation remains possible",
  async (t) => {
  const review = reviewCommands();
  const { workflow, terminal } = await terminalFixture(t, {
    review: review.respond,
  });
  await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "pipeline-stop-paused" });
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
    /reasons/,
  );
  await workflow.execute({
    action: "review-reject",
    submission_id: "abc123",
    reasons: [
      "Repeated canary matches on test zero-shot; canonical org/base comparison confirms a concrete suspicious score jump.",
    ],
  });
  await workflow.execute({ action: "review-show", submission_id: "other456" });
  terminal.prompts.push(EXTERNAL);
  const current = await workflow.execute({ action: "pipeline-start" });
  await assert.rejects(answer(workflow, current, "yes"), /stop at the pause/);
  await workflow.execute({ action: "pipeline-stop-paused" });
  await workflow.execute({ action: "harvest-preview" });
  await workflow.execute({ action: "harvest-write" });
  assert.ok(terminal.harvestArgs.includes("--exclude-models"));
  assert.ok(terminal.harvestArgs.includes("org/model"));
  terminal.prompts.push(EXTERNAL);
  const restarted = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await workflow.execute({ action: "review-show", submission_id: "abc123" });
  await workflow.execute({ action: "review-show", submission_id: "other456" });
  await answer(workflow, restarted, "yes");
  assert.equal(
    (await workflow.execute({ action: "pipeline-inspect" })).state,
    "completed",
  );
  const final = await workflow.execute({ action: "report" });
  assert.ok(
    final.findings.some(
      (finding) =>
        finding.includes("abc123") &&
        finding.includes("rejected") &&
        finding.includes("org/model"),
    ),
  );
  assert.ok(
    final.findings.some(
      (finding) => finding.includes("other456") && finding.includes("pending"),
    ),
  );
  assert.equal(review.effects.decisions[0].action, "reject");
  assert.equal(terminal.harvestWrites, 1);
});

test(
  "an unresolved submission with no trusted model ID blocks exclusion and continuation",
  async (t) => {
  const review = reviewCommands({ omitModel: true });
  const { workflow, terminal } = await terminalFixture(t, {
    review: review.respond,
  });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await assert.rejects(
    workflow.execute({ action: "review-show", submission_id: "abc123" }),
    /model ID/,
  );
  await assert.rejects(
    workflow.execute({ action: "harvest-preview" }),
    /trusted model ID/,
  );
  await assert.rejects(answer(workflow, current, "yes"));
  assert.equal(terminal.harvestWrites, 0);
  assert.deepEqual(review.effects.decisions, []);
});

test("approval uses useful reason flags and a matching current fingerprint", async (t) => {
  const review = reviewCommands();
  const { workflow } = await terminalFixture(t, { review: review.respond });
  await workflow.execute({ action: "review-list" });
  const shown = await workflow.execute({
    action: "review-show",
    submission_id: "abc123",
  });
  const outcome = await workflow.execute({
    action: "review-approve",
    submission_id: "abc123",
    plan_fingerprint: shown.fingerprint,
    reasons: [EVIDENCE],
  });
  assert.equal(outcome.outcome, "accepted");
  assert.deepEqual(review.effects.decisions, [
    { action: "approve", submission: "abc123", reasons: [EVIDENCE] },
  ]);
});

test("a changed fresh review plan cannot reach a terminal decision", async (t) => {
  const review = reviewCommands({ changePlan: true });
  const { workflow } = await terminalFixture(t, { review: review.respond });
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
      reasons: [EVIDENCE],
    }),
    /changed/,
  );
  assert.deepEqual(review.effects.decisions, []);
});

test("a failed terminal review blocks all later decisions, continuation, harvest writes and finalization", async (t) => {
  const review = reviewCommands({ fail: true });
  const { workflow, terminal } = await terminalFixture(t, {
    review: review.respond,
  });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "pipeline-stop-paused" });
  await workflow.execute({ action: "review-list" });
  const shown = await workflow.execute({
    action: "review-show",
    submission_id: "abc123",
  });
  const decision = {
    action: "review-approve",
    submission_id: "abc123",
    plan_fingerprint: shown.fingerprint,
    reasons: [EVIDENCE],
  };
  await assert.rejects(workflow.execute(decision), /uncertain/);
  await assert.rejects(
    workflow.execute({ ...decision, action: "review-reject" }),
    /uncertain/,
  );
  await assert.rejects(answer(workflow, current, "yes"), /uncertain/);
  await terminal.complete();
  await assert.rejects(
    workflow.execute({ action: "harvest-write" }),
    /uncertain/,
  );
  await assert.rejects(workflow.execute({ action: "finalize" }), /uncertain/);
  assert.equal(review.effects.decisions.length, 1);
  const report = await workflow.execute({ action: "report" });
  assert.ok(report.findings.some((finding) => finding.includes("uncertain")));
});

test("only an owned successful make attempt finalizes; stale prompts and collector success do not hide make failure", async (t) => {
  const { workflow, terminal, stateDir } = await terminalFixture(t, {
    autoComplete: false,
  });
  await mkdir(stateDir, { recursive: true });
  await writeFile(
    path.join(stateDir, "collection-fixture.json"),
    '{"status":"completed"}',
  );
  await assert.rejects(
    workflow.execute({ action: "finalize" }),
    /owned pipeline/,
  );
  const current = await workflow.execute({ action: "pipeline-start" });
  await assert.rejects(
    readFile(path.join(stateDir, "collection-fixture.json")),
    { code: "ENOENT" },
  );
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  // A complete collector report is not enough if a later make recipe failed.
  await terminal.complete(2);
  assert.equal(
    (await workflow.execute({ action: "pipeline-inspect" })).state,
    "failed",
  );
  await assert.rejects(
    workflow.execute({ action: "finalize" }),
    /exited successfully/,
  );
});

test("collector success without an exit sentinel and a failed collector with exit zero cannot finalize", async (t) => {
  const { workflow, terminal } = await terminalFixture(t, {
    autoComplete: false,
  });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  await terminal.complete();
  terminal.output = `old scrollback\n${EXTERNAL}y\nfixture$ `;
  assert.equal(
    (await workflow.execute({ action: "pipeline-inspect" })).state,
    "idle",
  );
  await assert.rejects(
    workflow.execute({ action: "finalize" }),
    /exited successfully/,
  );
  await terminal.complete(0, { status: "failed" });
  assert.equal(
    (await workflow.execute({ action: "pipeline-inspect" })).state,
    "failed",
  );
  await assert.rejects(
    workflow.execute({ action: "finalize" }),
    /successful collection report/,
  );
});

test("an owned no-change lifecycle completes without a preview or notification", async (t) => {
  const { workflow, terminal } = await terminalFixture(t, { launchRace: true });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  const final = await workflow.execute({ action: "finalize" });
  assert.equal(final.status, "completed");
  assert.equal(final.has_new_results, false);
  assert.equal(final.dev_server_url, undefined);
  assert.deepEqual(terminal.notifications, []);
});

test("new results start a loopback preview and notify its URL after owned make success", async (t) => {
  const { workflow, terminal } = await terminalFixture(t, {
    collection: {
      status: "completed",
      has_new_results: true,
      newly_added_models: ["org/model"],
      updated_models: [],
    },
  });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  const final = await workflow.execute({ action: "finalize" });
  assert.match(final.dev_server_url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
  assert.deepEqual(terminal.notifications, [final.dev_server_url]);
});

test("temporary banners are refused instead of being sent as sticky alerts", async (t) => {
  const { workflow, terminal } = await terminalFixture(t, {
    alertStyle: "banners",
    collection: { status: "completed", has_new_results: true, newly_added_models: ["org/model"], updated_models: [] },
  });
  const current = await workflow.execute({ action: "pipeline-start" });
  await workflow.execute({ action: "review-list" });
  await answer(workflow, current, "yes");
  await assert.rejects(workflow.execute({ action: "finalize" }), /Sticky notifications are required/);
  assert.deepEqual(terminal.notifications, []);
});

test("public reads follow only bounded allowlisted HTTPS redirects without credentials", async () => {
  const requests = [];
  const workflow = createResultsWorkflow({
    runId: null,
    fetchImpl: async (url, options) => {
      requests.push({ url: String(url), credentials: options.credentials });
      if (new URL(url).pathname.includes("/resolve/main/"))
        return new Response(null, {
          status: 307,
          headers: {
            location: "/api/resolve-cache/models/org/model/revision/README.md",
          },
        });
      return new Response("public model card");
    },
  });
  const result = await workflow.execute({
    action: "read-public",
    url: "https://huggingface.co/org/model/resolve/main/README.md",
  });
  assert.equal(result.text, "public model card");
  assert.match(result.url, /\/api\/resolve-cache\//);
  assert.ok(requests.every((request) => request.credentials === "omit"));
  for (const destination of [
    "http://127.0.0.1/",
    "https://user:password@huggingface.co/model",
    "https://untrusted-cdn.example/model",
    "https://huggingface.co.evil.example/model",
  ]) {
    let followed = false;
    const blocked = createResultsWorkflow({
      runId: null,
      fetchImpl: async (url) => {
        if (String(url) !== "https://hf.co/org/model") followed = true;
        return new Response(null, {
          status: 302,
          headers: { location: destination },
        });
      },
    });
    await assert.rejects(
      blocked.execute({
        action: "read-public",
        url: "https://hf.co/org/model",
      }),
      /allowlisted/,
    );
    assert.equal(followed, false);
  }
  const loop = createResultsWorkflow({
    runId: null,
    fetchImpl: async () =>
      new Response(null, { status: 302, headers: { location: "/loop" } }),
  });
  await assert.rejects(
    loop.execute({ action: "read-public", url: "https://hf.co/loop" }),
    /redirect limit/,
  );
});

test("public reads bound returned text and cancellation reaches the request", async () => {
  const workflow = createResultsWorkflow({
    runId: null,
    fetchImpl: async () => new Response("x".repeat(60000)),
  });
  const result = await workflow.execute({
    action: "read-public",
    url: "https://docs.x.ai/docs/models",
  });
  assert.equal(Buffer.byteLength(result.text), 50000);
  assert.equal(result.truncated, true);
  const abort = new AbortController();
  const waiting = createResultsWorkflow({
    runId: null,
    fetchImpl: (_url, options) =>
      new Promise((_resolve, reject) =>
        options.signal.addEventListener(
          "abort",
          () => reject(new Error("cancelled")),
          { once: true },
        ),
      ),
  });
  const pending = waiting.execute(
    { action: "read-public", url: "https://hf.co/org/model" },
    abort.signal,
  );
  abort.abort();
  await assert.rejects(pending, /cancelled/);
});

test("canonical reads preserve nested EEE split/shot evidence, sample transparently and discover comparator models", async (t) => {
  const root = await temporaryRoot(t);
  const shared = path.join(root, "shared-results");
  await mkdir(path.join(shared, "org-model"), { recursive: true });
  await symlink(shared, path.join(root, "results"), "dir");
  const record = {
    model_info: {
      name: '<a href="https://hf.co/org/model">org/model (zero-shot, val)</a>',
    },
    eval_library: {
      additional_details: {
        dataset: "dataset",
        validation_split: true,
        few_shot: false,
      },
    },
    scores: { accuracy: 80 },
  };
  await Promise.all(
    Array.from({ length: 53 }, (_, index) =>
      writeFile(
        path.join(shared, "org-model", `dataset-${index}.json`),
        JSON.stringify(record),
      ),
    ),
  );
  await writeFile(
    path.join(shared, "comparator.json"),
    JSON.stringify({ ...record, model_info: { id: "org/base" } }),
  );
  const outside = path.join(root, "outside");
  await mkdir(outside);
  await writeFile(
    path.join(outside, "leak.json"),
    JSON.stringify({ ...record, model_info: { name: "secret/ignored" } }),
  );
  await symlink(outside, path.join(shared, "nested-link"), "dir");
  const workflow = createResultsWorkflow({ root });
  const evidence = await workflow.execute({
    action: "canonical-results",
    model_id: "org/model",
    dataset: "dataset",
  });
  assert.equal(evidence.records.length, 50);
  assert.equal(evidence.omitted_count, 3);
  assert.deepEqual(
    evidence.records[0].eval_library.additional_details,
    record.eval_library.additional_details,
  );
  const comparators = await workflow.execute({
    action: "canonical-results",
    model_prefix: "org/",
    dataset: "dataset",
  });
  assert.deepEqual(comparators.models, ["org/base", "org/model"]);
  assert.deepEqual(
    (await workflow.execute({ action: "canonical-results" })).models,
    ["org/base", "org/model"],
  );
  assert.deepEqual(
    (
      await workflow.execute({
        action: "canonical-results",
        model_id: "absent/model",
      })
    ).records,
    [],
  );
});

test("unsupported actions, private URLs and closed workflows cannot invoke commands", async () => {
  let calls = 0;
  const workflow = createResultsWorkflow({
    runId: null,
    exec: () => {
      calls++;
      throw new Error("must not run");
    },
  });
  await assert.rejects(workflow.execute({ action: "deploy" }), /Unsupported/);
  await assert.rejects(
    workflow.execute({ action: "read-public", url: "http://127.0.0.1/" }),
    /allowlisted/,
  );
  await workflow.close();
  await assert.rejects(workflow.execute({ action: "report" }), /closed/);
  assert.equal(calls, 0);
});

// Credential-free integration fixture: an isolated tmux server and temporary
// Makefile exercise real job control, line wrapping and the exit-status sentinel.
const hasTmux = spawnSync("tmux", ["-V"], { encoding: "utf8" }).status === 0;
test(
  "real tmux handles wrapped metadata prompts and successful shell return",
  { skip: !hasTmux },
  async (t) => {
    const root = await temporaryRoot(t);
    const socket = `euroeval-test-${process.pid}-${Date.now()}`;
    t.after(() =>
      spawnSync("tmux", ["-L", socket, "kill-server"], { stdio: "ignore" }),
    );
    const model =
      "organisation/very-long-credential-free-fixture-model-with-a-wrapped-prompt";
    await writeFile(
      path.join(root, "Makefile"),
      `leaderboards:\n\t@printf 'External volunteer review complete? [y/N]: '; read answer; [ "$$answer" = y ]\n\t@printf "Is '${model}' commercially licensed? (https://hf.co/${model}) [y/n] "; read answer; [ "$$answer" = y ]\n\t@printf '%s' '{"status":"completed","has_new_results":false,"newly_added_models":[],"updated_models":[]}' > "$$EUROEVAL_RESULTS_REPORT_PATH"\n`,
    );
    const workflow = createResultsWorkflow({
      root,
      runId: "real-tmux",
      exec(program, args, options) {
        if (program === "tmux")
          return spawn(
            program,
            ["-L", socket, "-f", "/dev/null", ...args],
            options,
          );
        if (program === "pgrep" && args[0] === "-fl")
          return processAdapter(() => ({ code: 1 }))(program, args, options);
        if (program === "bash")
          return processAdapter(() => ({}))(program, args, options); // No detached long-lived watcher in the fixture.
        if (program === "uv")
          return processAdapter((_program, uvArgs) => uvArgs.includes("leaderboards.collection_runtime") ? ({ stdout: '{"pipelines":[]}' }) : uvArgs.includes("excluded-models") ? ({ stdout: "[]" }) : ({
            stderr:
              "Pending volunteer submissions:\nNo pending volunteer submissions found.\n",
          }))(program, args, options);
        return spawn(program, args, options);
      },
    });
    t.after(() => workflow.close());
    await workflow.execute({ action: "pipeline-prepare" });
    let current = await workflow.execute({ action: "pipeline-start" });
    assert.equal(current.prompt_kind, "external-review");
    await workflow.execute({ action: "review-list" });
    await answer(workflow, current, "yes");
    const deadline = Date.now() + 10000;
    do {
      current = await workflow.execute({ action: "pipeline-inspect" });
      if (current.prompt_kind === "commercial-license") break;
      await new Promise((resolve) => setTimeout(resolve, 25));
    } while (Date.now() < deadline);
    assert.equal(current.prompt_kind, "commercial-license");
    await answer(workflow, current, "yes");
    do {
      current = await workflow.execute({ action: "pipeline-inspect" });
      if (current.state === "completed") break;
      await new Promise((resolve) => setTimeout(resolve, 25));
    } while (Date.now() < deadline);
    assert.equal(current.state, "completed");
    assert.equal(
      (await workflow.execute({ action: "finalize" })).has_new_results,
      false,
    );
  },
);
