import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { mkdir, readFile, writeFile, rename } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const MAX_OUTPUT = 12000;
const MAX_WEB_BYTES = 50000;
const PROMPT = "External volunteer review complete? [y/N]: ";
const SAFE_HOSTS = new Set([
  "huggingface.co",
  "github.com",
  "raw.githubusercontent.com",
  "api.github.com",
  "opensource.org",
]);
const SHELLS = new Set(["bash", "zsh", "sh", "fish", "dash", "ksh"]);

/**
 * Create the fixed-action EuroEval results workflow.
 *
 * Actions are deliberately limited to local harvesting/review, public evidence
 * gathering, a marked owned tmux job, and a loopback development preview. A worker
 * run must provide a stable runId so collection reports cannot be confused with
 * stale results. `close` cancels only a pipeline owned by this instance.
 */
export function createResultsWorkflow({
  root = ROOT,
  stateDir,
  runId = process.env.EUROEVAL_RESULTS_RUN_ID,
  exec = spawn,
  fetchImpl = fetch,
} = {}) {
  const project = resolve(root);
  const state = resolve(stateDir ?? resolve(project, ".pi/euroeval-results"));
  const id = runId;
  const collectorReport = id
    ? resolve(state, `collection-${safeId(id)}.json`)
    : null;
  const reportPath = resolve(state, "report.json");
  const resource = randomUUID().replaceAll("-", "").slice(0, 12);
  const session = `euroeval-results-${resource}`;
  const marker = `pi-${process.pid}-${resource}`;
  let closed = false;
  let actionSignal;
  let ownedPipeline = false;
  let ownedSession = false;
  let decisionUncertain = false;
  let lastShown = new Map();
  let listedSubmissions = new Set();
  let findings = [];

  async function command(program, args, options = {}) {
    if (closed && !options.allowClosed) throw new Error("Workflow is closed.");
    const child = exec(program, args, {
      cwd: options.cwd ?? project,
      env: options.env ?? process.env,
      encoding: "utf8",
      signal: options.signal ?? actionSignal,
      stdio: options.stdio ?? ["ignore", "pipe", "pipe"],
      detached: options.detached ?? false,
    });
    return await new Promise((resolvePromise, reject) => {
      let stdout = "";
      let stderr = "";
      child.stdout?.on("data", (part) => {
        stdout = (stdout + part).slice(-MAX_OUTPUT);
      });
      child.stderr?.on("data", (part) => {
        stderr = (stderr + part).slice(-MAX_OUTPUT);
      });
      child.once("error", reject);
      child.once("close", (code, signal) => {
        resolvePromise({ code, signal, stdout, stderr, child });
      });
    });
  }

  async function checked(program, args, options) {
    const result = await command(program, args, options);
    if (result.code !== 0)
      throw new Error(
        `${program} failed (${result.code ?? result.signal}): ${(result.stderr || result.stdout).slice(-4000)}`,
      );
    return result;
  }

  function requireRunId() {
    if (!id || !/^[A-Za-z0-9._-]{1,100}$/.test(id))
      throw new Error(
        "EUROEVAL_RESULTS_RUN_ID is required and must be a safe identifier.",
      );
  }

  async function pipelineActive() {
    const result = await command("pgrep", [
      "-fl",
      "collect_evaluation_results.py|make (force-)?leaderboards|generate_leaderboards.py",
    ]);
    if (result.code === 1) return [];
    if (result.code !== 0)
      throw new Error(
        `Could not safely inspect active collection processes: ${result.stderr}`,
      );
    return result.stdout
      .split("\n")
      .filter(Boolean)
      .filter(
        (line) => !line.includes("workflow.mjs") && !line.includes("run.mjs"),
      );
  }

  async function harvest(write) {
    if (write && (await pipelineActive()).length)
      throw new Error(
        "Refusing to write harvested results while any collection pipeline is active.",
      );
    const args = ["run", "src/scripts/harvest.py"];
    if (write) args.push("--write");
    const result = await checked("uv", args);
    try {
      return JSON.parse(result.stdout);
    } catch {
      throw new Error("Harvester did not return valid JSON.");
    }
  }

  async function tmux(args, options) {
    return checked("tmux", args, options);
  }

  async function createOwnedShell(label) {
    const sessions = await command("tmux", [
      "list-sessions",
      "-F",
      "#{session_name}",
    ]);
    if (
      sessions.code !== 0 &&
      !/no server running|no sessions/i.test(sessions.stderr)
    )
      throw new Error("Cannot verify existing tmux sessions.");
    const name = `${session}-${label}`;
    await tmux([
      "new-session",
      "-d",
      "-P",
      "-F",
      "#{session_id}",
      "-s",
      name,
      "-c",
      project,
    ]);
    await tmux(["set-option", "-t", name, "@pi_agent", marker]);
    const pane = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_pid}",
    ]);
    const shell = await checked("ps", [
      "-p",
      pane.stdout.trim(),
      "-o",
      "comm=",
    ]);
    if (!SHELLS.has(shell.stdout.trim().split("/").at(-1))) {
      await tmux(["kill-session", "-t", name]);
      throw new Error("Owned tmux pane did not start in an ordinary shell.");
    }
    ownedSession = true;
    return name;
  }

  async function startWatcher(name) {
    // Watch only this marked session and close it after 60s of verified idle shell.
    const script = `session=$1 marker=$2; idle_since=; while tmux has-session -t "$session" 2>/dev/null; do marked=$(tmux show-option -qv -t "$session" @pi_agent 2>/dev/null); [[ $marked == "$marker" ]] || exit 0; attached=$(tmux display-message -pt "$session" '#{session_attached}' 2>/dev/null) || exit 0; panes=$(tmux list-panes -s -t "$session" -F '#{pane_pid} #{pane_current_command}' 2>/dev/null) || exit 0; idle=1; [[ $attached == 0 && -n $panes ]] || idle=0; while read -r pid shell; do case $shell in sh|bash|zsh|fish|dash|ksh) ;; *) idle=0;; esac; status=$(ps -p "$pid" -o pgid= -o tpgid= -o comm=) || idle=0; read -r pgid fg comm <<< "$status"; [[ $pgid == "$fg" && \${comm##*/} == "$shell" ]] || idle=0; pgrep -P "$pid" >/dev/null 2>&1 && idle=0; done <<< "$panes"; if [[ $idle == 1 ]]; then [[ -n $idle_since ]] || idle_since=$SECONDS; if (( SECONDS-idle_since >= 60 )); then tmux kill-session -t "$session"; exit 0; fi; else idle_since=; fi; sleep 5; done`;
    const child = exec("bash", ["-c", script, "watcher", name, marker], {
      cwd: project,
      stdio: "ignore",
      detached: true,
    });
    child.unref?.();
  }

  async function sendOwned(name, text) {
    if (!ownedSession || !name.startsWith(session))
      throw new Error(
        "Refusing to type into a session not owned by this workflow.",
      );
    await tmux(["send-keys", "-t", `${name}:0.0`, "-l", text]);
    await tmux(["send-keys", "-t", `${name}:0.0`, "Enter"]);
  }

  async function capture(name) {
    if (!ownedSession || !name.startsWith(session))
      throw new Error("Session is not owned by this workflow.");
    const result = await checked("tmux", [
      "capture-pane",
      "-pt",
      `${name}:0.0`,
      "-S",
      "-80",
    ]);
    return result.stdout;
  }

  async function pipelineStart() {
    requireRunId();
    const active = await pipelineActive();
    if (active.length)
      throw new Error(
        "An unrelated evaluation-results pipeline is active; refusing to start another.",
      );
    const name = `${session}-pipeline`;
    const existing = await command("tmux", ["has-session", "-t", name]);
    if (existing.code === 0 && ownedSession) {
      const current = await checked("tmux", [
        "display-message",
        "-pt",
        `${name}:0.0`,
        "#{pane_current_command}",
      ]);
      if (!SHELLS.has(current.stdout.trim()))
        throw new Error(
          "Previously owned pipeline shell is not idle; refusing to replace its foreground job.",
        );
    } else if (existing.code === 0) {
      throw new Error(
        "A tmux session with the workflow name exists but is not owned; refusing to use it.",
      );
    } else {
      await createOwnedShell("pipeline");
    }
    const commandText = `EUROEVAL_RESULTS_LOCAL_REVIEW=1 EUROEVAL_RESULTS_REPORT_PATH=${shellQuote(collectorReport)} make leaderboards`;
    ownedPipeline = true;
    await sendOwned(name, commandText);
    await startWatcher(name);
    const outcome = await waitForPrompt(name, 10000);
    return { session: name, ...outcome };
  }

  async function waitForPrompt(name, timeout = 2500) {
    const deadline = Date.now() + timeout;
    let output = "";
    while (Date.now() < deadline) {
      output = await capture(name);
      if (output.includes(PROMPT))
        return {
          state: "waiting",
          prompt: PROMPT,
          prompt_token: token(output),
          output: output.slice(-6000),
        };
      const pane = await checked("tmux", [
        "display-message",
        "-pt",
        `${name}:0.0`,
        "#{pane_current_command}",
      ]);
      if (SHELLS.has(pane.stdout.trim()))
        return { state: "idle", output: output.slice(-6000) };
      await delay(350);
    }
    return { state: "running", output: output.slice(-6000) };
  }

  async function inspectPipeline() {
    if (!ownedPipeline) throw new Error("No pipeline owned by this workflow.");
    const name = `${session}-pipeline`;
    const output = await capture(name);
    const pane = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_current_command}",
    ]);
    if (output.includes(PROMPT))
      return {
        state: "waiting",
        prompt: PROMPT,
        prompt_token: token(output),
        output: output.slice(-6000),
      };
    if (SHELLS.has(pane.stdout.trim())) {
      const report = await readCollectionReport();
      if (
        report?.status === "completed" ||
        report?.status === "blocked" ||
        report?.status === "failed"
      )
        return { state: report.status, report, output: output.slice(-6000) };
      return { state: "idle", output: output.slice(-6000) };
    }
    return { state: "running", output: output.slice(-6000) };
  }

  async function readCollectionReport() {
    if (!collectorReport) return null;
    try {
      return JSON.parse(await readFile(collectorReport, "utf8"));
    } catch {
      return null;
    }
  }

  async function stopPaused() {
    if (!ownedPipeline || !ownedSession)
      throw new Error("No owned paused pipeline to stop.");
    const name = `${session}-pipeline`;
    const state = await inspectPipeline();
    if (state.state !== "waiting" || state.prompt !== PROMPT)
      throw new Error(
        "Pipeline is not paused at the recognised external-review prompt.",
      );
    const tokenBefore = state.prompt_token;
    const latest = await capture(name);
    if (!latest.includes(PROMPT) || token(latest) !== tokenBefore)
      throw new Error("Pipeline prompt changed; refusing to interrupt it.");
    const pid = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_pid}",
    ]);
    const job = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_current_command}",
    ]);
    if (!job.stdout.trim() || SHELLS.has(job.stdout.trim()))
      throw new Error("No foreground pipeline process is running.");
    await tmux(["send-keys", "-t", `${name}:0.0`, "C-c"]);
    await delay(500);
    const after = await checked("ps", ["-p", pid.stdout.trim(), "-o", "comm="]);
    if (!SHELLS.has(after.stdout.trim().split("/").at(-1)))
      throw new Error(
        "Owned shell did not return to an idle prompt after stopping.",
      );
    ownedPipeline = false;
    return { state: "stopped-paused", session: name };
  }

  async function reviewList() {
    const result = await checked("uv", [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
      "list",
    ]);
    const output = result.stdout + result.stderr;
    listedSubmissions = new Set(
      [
        ...output.matchAll(/^([A-Za-z0-9][A-Za-z0-9._-]{0,100})\\s+issue=/gm),
      ].map((match) => match[1]),
    );
    return { output, submission_ids: [...listedSubmissions] };
  }

  async function reviewShow(submissionId) {
    const sid = validateSubmission(submissionId);
    if (!listedSubmissions.has(sid))
      throw new Error(
        "List pending submissions before showing an individual submission.",
      );
    const result = await checked("uv", [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
      "show",
      sid,
      "--verbose",
    ]);
    const output = result.stdout + result.stderr;
    const fingerprint = output.match(
      /Approval plan fingerprint:\s*([a-f0-9]{32,128})/i,
    )?.[1];
    lastShown.set(sid, { fingerprint, output, at: Date.now() });
    return { submission_id: sid, output, fingerprint: fingerprint ?? null };
  }

  async function reviewDecision(action, input) {
    if (decisionUncertain)
      throw new Error(
        "A previous terminal review decision had an uncertain outcome; no further decisions are allowed.",
      );
    const sid = validateSubmission(input.submission_id);
    const shown = lastShown.get(sid);
    if (!shown)
      throw new Error("Run review-show for this submission before deciding.");
    if (Date.now() - shown.at > 10 * 60 * 1000)
      throw new Error(
        "Displayed review evidence expired; show the submission again.",
      );
    const args = [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
    ];
    let reviewer;
    if (action === "review-approve") {
      if (!shown.fingerprint || input.plan_fingerprint !== shown.fingerprint)
        throw new Error(
          "Approval requires the exact fingerprint from the latest show.",
        );
      reviewer = await checked("gh", ["api", "user", "--jq", ".login"]);
      const login = reviewer.stdout.trim();
      if (!/^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$/.test(login))
        throw new Error("Could not verify a valid GitHub reviewer login.");
      args.push(
        "--reviewer",
        login,
        "approve",
        sid,
        "--plan-fingerprint",
        shown.fingerprint,
        "--quiet",
      );
    } else {
      if (
        !Array.isArray(input.reasons) ||
        input.reasons.length === 0 ||
        input.reasons.some(
          (reason) =>
            typeof reason !== "string" ||
            reason.trim().length < 8 ||
            reason.length > 500,
        )
      )
        throw new Error(
          "Rejection requires concrete recorded evidence reasons.",
        );
      reviewer = await checked("gh", ["api", "user", "--jq", ".login"]);
      const login = reviewer.stdout.trim();
      if (!/^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$/.test(login))
        throw new Error("Could not verify a valid GitHub reviewer login.");
      args.push(
        "--reviewer",
        login,
        "reject",
        sid,
        ...input.reasons.flatMap((reason) => ["--reason", reason.trim()]),
        "--quiet",
      );
    }
    let result;
    try {
      result = await command("uv", args);
    } catch (error) {
      decisionUncertain = true;
      throw error;
    }
    if (result.code !== 0) {
      decisionUncertain = true;
      throw new Error(
        `Review decision outcome is uncertain; do not retry. ${(result.stderr || result.stdout).slice(-3000)}`,
      );
    }
    lastShown.delete(sid);
    return {
      submission_id: sid,
      outcome: action === "review-approve" ? "accepted" : "rejected",
      output: result.stdout + result.stderr,
    };
  }

  async function readPublic(url) {
    const parsed = safePublicUrl(url);
    let response;
    try {
      response = await fetchImpl(parsed, {
        redirect: "error",
        signal: AbortSignal.timeout(10000),
        headers: { "user-agent": "EuroEval-results-review/1.0" },
      });
    } catch (error) {
      throw new Error(
        `Public evidence request failed safely: ${error.message}`,
      );
    }
    if (!response.ok)
      throw new Error(`Public evidence returned HTTP ${response.status}.`);
    const reader = response.body?.getReader();
    let text = "";
    if (!reader && typeof response.text === "function")
      text = (await response.text()).slice(0, MAX_WEB_BYTES);
    if (reader) {
      let size = 0;
      while (size < MAX_WEB_BYTES) {
        const { done, value } = await reader.read();
        if (done) break;
        const chunk = value.subarray(0, MAX_WEB_BYTES - size);
        text += new TextDecoder().decode(chunk, {
          stream: size + chunk.length < MAX_WEB_BYTES,
        });
        size += chunk.length;
        if (chunk.length < value.length) {
          await reader.cancel();
          break;
        }
      }
      if (size >= MAX_WEB_BYTES) await reader.cancel();
    }
    return { url: parsed.href, status: response.status, text };
  }

  async function canonicalResults(input) {
    const model = String(input.model_id ?? "").trim();
    const dataset = input.dataset == null ? null : String(input.dataset).trim();
    if (
      !model ||
      model.length > 300 ||
      /[\0\r\n]/.test(model) ||
      (dataset !== null &&
        (!dataset || dataset.length > 200 || /[\0\r\n]/.test(dataset)))
    )
      throw new Error("A valid model_id and optional dataset are required.");
    const base = resolve(project, "results");
    const { readdir, readFile: rf, stat } = await import("node:fs/promises");
    const found = [];
    async function walk(dir, depth) {
      if (depth > 4 || found.length >= 100) return;
      let entries;
      try {
        entries = await readdir(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        const path = resolve(dir, entry.name);
        if (!path.startsWith(`${base}/`)) continue;
        if (entry.isDirectory()) await walk(path, depth + 1);
        else if (entry.isFile() && entry.name.endsWith(".json")) {
          try {
            if ((await stat(path)).size > 2_000_000) continue;
            const value = JSON.parse(await rf(path, "utf8"));
            if (
              (value.model_id === model || value.model === model) &&
              (!dataset || value.dataset === dataset)
            )
              found.push(value);
          } catch {
            /* malformed historical record is not evidence */
          }
        }
      }
    }
    await walk(base, 0);
    return {
      model_id: model,
      ...(dataset ? { dataset } : {}),
      records: found.slice(0, 50),
    };
  }

  async function answerPrompt(input) {
    if (
      !ownedPipeline ||
      input.prompt !== PROMPT ||
      !["yes", "no"].includes(input.answer)
    )
      throw new Error(
        "Only the recognised external-review confirmation prompt accepts a yes/no answer.",
      );
    const name = `${session}-pipeline`;
    const current = await inspectPipeline();
    if (
      current.state !== "waiting" ||
      current.prompt_token !== input.prompt_token
    )
      throw new Error("The current prompt changed; no response was sent.");
    const latest = await capture(name);
    if (!latest.includes(PROMPT) || token(latest) !== input.prompt_token)
      throw new Error("Prompt token no longer matches; no response was sent.");
    const panePid = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_pid}",
    ]);
    const currentCommand = await checked("tmux", [
      "display-message",
      "-pt",
      `${name}:0.0`,
      "#{pane_current_command}",
    ]);
    if (SHELLS.has(currentCommand.stdout.trim()))
      throw new Error(
        "Pipeline is not the foreground job; refusing to type into the shell.",
      );
    const processState = await checked("ps", [
      "-p",
      panePid.stdout.trim(),
      "-o",
      "pgid= -o tpgid=",
    ]);
    const [pgid, tpgid] = processState.stdout.trim().split(/\s+/);
    if (!pgid || pgid !== tpgid)
      throw new Error(
        "Pipeline is not the foreground job; refusing to type into the shell.",
      );
    await tmux([
      "send-keys",
      "-t",
      `${name}:0.0`,
      "-l",
      input.answer === "yes" ? "y" : "n",
    ]);
    await tmux(["send-keys", "-t", `${name}:0.0`, "Enter"]);
    return { state: "answered", answer: input.answer };
  }

  async function launchPreview() {
    const sessions = await command("tmux", [
      "list-sessions",
      "-F",
      "#{session_name}",
    ]);
    if (
      sessions.code !== 0 &&
      !/no server running|no sessions/i.test(sessions.stderr)
    )
      throw new Error("Cannot verify existing tmux sessions.");
    const port = await freePort();
    const name = await createOwnedShell("preview");
    await sendOwned(
      name,
      `pnpm run dev -- --host 127.0.0.1 --port ${port} --strictPort`,
    );
    await startWatcher(name);
    const readyBy = Date.now() + 30000;
    let ready = false;
    while (Date.now() < readyBy) {
      try {
        const response = await fetchImpl(`http://127.0.0.1:${port}/`, {
          redirect: "error",
          signal: AbortSignal.timeout(1000),
        });
        if (response.ok) {
          ready = true;
          break;
        }
      } catch {
        /* wait for dev server */
      }
      await delay(500);
    }
    if (!ready)
      throw new Error(
        "Loopback development server did not become ready; the occupied process was not stopped.",
      );
    const url = `http://127.0.0.1:${port}/`;
    let notice;
    try {
      notice = await command("terminal-notifier", [
        "-title",
        "EuroEval",
        "-message",
        "New EuroEval results are ready for local review.",
        "-open",
        url,
      ]);
    } catch (error) {
      notice = { code: 127, stderr: error.message, stdout: "" };
    }
    return {
      dev_server_url: url,
      alerts_preference_required: true,
      notification_sent: notice.code === 0,
      notification_error:
        notice.code === 0
          ? null
          : (
              notice.stderr ||
              notice.stdout ||
              "terminal-notifier failed"
            ).slice(0, 500),
    };
  }

  async function finalize(input) {
    requireRunId();
    const collection = await readCollectionReport();
    if (!collection || collection.status !== "completed")
      throw new Error(
        "Cannot finalize without a successful collection report for this run.",
      );
    if (ownedPipeline) {
      const pipeline = await inspectPipeline();
      if (pipeline.state !== "completed")
        throw new Error(
          "Cannot finalize until the owned leaderboard pipeline has exited successfully.",
        );
    }
    const added = Array.isArray(collection.newly_added_models)
      ? collection.newly_added_models
      : [];
    const updated = Array.isArray(collection.updated_models)
      ? collection.updated_models
      : [];
    const hasNew = Boolean(
      collection.has_new_results && (added.length || updated.length),
    );
    let preview = null;
    if (hasNew) preview = await launchPreview();
    const final = {
      status: "completed",
      has_new_results: hasNew,
      newly_added_models: added,
      updated_models: updated,
      findings: [
        ...findings,
        ...(Array.isArray(input.findings)
          ? input.findings
              .filter((x) => typeof x === "string")
              .map((x) => x.slice(0, 1000))
          : []),
        ...(preview?.notification_error
          ? [
              `Desktop notification was not delivered: ${preview.notification_error}`,
            ]
          : []),
      ].slice(0, 100),
      ...(preview ? { dev_server_url: preview.dev_server_url } : {}),
      sticky_alert_requires_alerts_setting: true,
      run_id: id,
    };
    await mkdir(state, { recursive: true });
    const temp = `${reportPath}.${randomUUID()}.tmp`;
    await writeFile(temp, `${JSON.stringify(final, null, 2)}\n`, {
      mode: 0o600,
    });
    await rename(temp, reportPath);
    return final;
  }

  async function execute(input, signal) {
    if (closed) throw new Error("Workflow is closed.");
    if (signal?.aborted) throw new Error("Workflow action was cancelled.");
    if (!input || typeof input !== "object" || typeof input.action !== "string")
      throw new Error("A workflow action is required.");
    actionSignal = signal;
    try {
      switch (input.action) {
        case "harvest-preview":
          return await harvest(false);
        case "harvest-write":
          return await harvest(true);
        case "pipeline-start":
          return await pipelineStart();
        case "pipeline-inspect":
          return await inspectPipeline();
        case "pipeline-stop-paused":
          return await stopPaused();
        case "review-list":
          return await reviewList();
        case "review-show":
          return await reviewShow(input.submission_id);
        case "review-approve":
        case "review-reject":
          return await reviewDecision(input.action, input);
        case "read-public":
          return await readPublic(input.url);
        case "canonical-results":
          return await canonicalResults(input);
        case "answer-prompt":
          return await answerPrompt(input);
        case "finalize":
          return await finalize(input);
        case "report": {
          try {
            return JSON.parse(await readFile(reportPath, "utf8"));
          } catch {
            return {
              status: "running",
              has_new_results: false,
              newly_added_models: [],
              updated_models: [],
            };
          }
        }
        case "finding": {
          const text = String(input.text ?? "").trim();
          if (!text || text.length > 1000)
            throw new Error("Finding must be 1–1000 characters.");
          findings.push(text);
          return { recorded: true, count: findings.length };
        }
        default:
          throw new Error("Unsupported EuroEval workflow action.");
      }
    } finally {
      actionSignal = undefined;
    }
  }

  async function close() {
    closed = true;
    if (ownedPipeline && ownedSession) {
      try {
        const current = await command(
          "tmux",
          [
            "display-message",
            "-pt",
            `${session}-pipeline:0.0`,
            "#{pane_current_command}",
          ],
          { allowClosed: true },
        );
        if (!SHELLS.has(current.stdout.trim()))
          await command(
            "tmux",
            ["send-keys", "-t", `${session}-pipeline:0.0`, "C-c"],
            { allowClosed: true },
          );
      } catch {
        /* best-effort cancellation only for our session */
      }
    }
    // A successful preview deliberately survives worker shutdown.
  }

  return { execute, close };
}

function safeId(value) {
  return String(value).replace(/[^A-Za-z0-9._-]/g, "_");
}
function validateSubmission(value) {
  const result = String(value ?? "");
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,100}$/.test(result))
    throw new Error("Invalid submission identifier.");
  return result;
}
function shellQuote(value) {
  return `'${String(value).replaceAll("'", "'\\''")}'`;
}
function token(text) {
  const index = text.lastIndexOf(PROMPT);
  return index < 0
    ? null
    : `${index}:${text.slice(Math.max(0, index - 100), index + PROMPT.length)}`;
}
function delay(ms) {
  return new Promise((resolvePromise) => setTimeout(resolvePromise, ms));
}
function safePublicUrl(value) {
  const url = new URL(String(value));
  if (
    url.protocol !== "https:" ||
    url.username ||
    url.password ||
    url.port ||
    !SAFE_HOSTS.has(url.hostname.toLowerCase())
  )
    throw new Error(
      "Evidence URL is outside the allowlisted public HTTPS sources.",
    );
  return url;
}
async function freePort() {
  const { createServer } = await import("node:net");
  return await new Promise((resolvePromise, reject) => {
    const socket = createServer();
    socket.once("error", reject);
    socket.listen(0, "127.0.0.1", () => {
      const address = socket.address();
      const port = address.port;
      socket.close((error) => (error ? reject(error) : resolvePromise(port)));
    });
  });
}
