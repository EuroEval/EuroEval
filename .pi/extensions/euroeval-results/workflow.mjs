import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { stripVTControlCharacters } from "node:util";
import {
  mkdir,
  readFile,
  writeFile,
  rename,
  rm,
  realpath,
  readdir,
  lstat,
} from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const MAX_OUTPUT = 2_000_000;
const MAX_WEB_BYTES = 50000;
const SAFE_HOSTS = new Set([
  "huggingface.co",
  "hf.co",
  "openai.com",
  "www.openai.com",
  "platform.openai.com",
  "developers.openai.com",
  "anthropic.com",
  "www.anthropic.com",
  "docs.anthropic.com",
  "platform.claude.com",
  "ai.google.dev",
  "cloud.google.com",
  "docs.cloud.google.com",
  "deepmind.google",
  "x.ai",
  "docs.x.ai",
  "github.com",
  "raw.githubusercontent.com",
  "api.github.com",
  "opensource.org",
]);
const SHELLS = new Set([
  "bash",
  "zsh",
  "sh",
  "fish",
  "dash",
  "ksh",
  "mksh",
  "tcsh",
  "csh",
  "nu",
]);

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
  let adoptedPipeline = null;
  let completedAdoption = null;
  const decisionJournal = resolve(project, ".pi/euroeval-results/review-decision.pending.json");
  let prepared = false;
  let ownedSession = false;
  let decisionUncertain = false;
  let attempt = null;
  let workRevision = 0;
  let attemptWorkRevision = -1;
  let reviewListed = false;
  let pausedPipelineStopped = false;
  let exclusionHarvestWritten = false;
  let exclusionPreviewSafe = false;
  const reviewedSubmissions = new Set();
  const observedSubmissions = new Set();
  const decisions = new Map();
  const submissionModels = new Map();
  const durableRejectedModels = new Set();
  let lastShown = new Map();
  let listedSubmissions = new Set();
  let findings = [];
  const errors = [];
  let finalReport = null;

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
      let bytes = 0;
      let overflow = false;
      function collect(part, stream) {
        bytes += Buffer.byteLength(part);
        if (bytes > MAX_OUTPUT) {
          overflow = true;
          child.kill?.("SIGTERM");
          return;
        }
        if (stream === "stdout") stdout += part;
        else stderr += part;
      }
      child.stdout?.setEncoding("utf8");
      child.stderr?.setEncoding("utf8");
      child.stdout?.on("data", (part) => collect(part, "stdout"));
      child.stderr?.on("data", (part) => collect(part, "stderr"));
      child.once("error", reject);
      child.once("close", (code, signal) => {
        if (overflow) {
          reject(
            new Error(
              `${program} output exceeded the ${MAX_OUTPUT}-byte transport limit; no partial output was used. Terminal decisions must not be retried if attempted.`,
            ),
          );
          return;
        }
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

  async function runtime(args) {
    const result = await checked("uv", ["run", "python", "-m", "leaderboards.collection_runtime", ...args]);
    try {
      return JSON.parse(result.stdout);
    } catch {
      throw new Error("Collection runtime returned invalid JSON.");
    }
  }

  async function processSnapshot() {
    const result = await checked("ps", ["-ax", "-o", "pid=", "-o", "ppid=", "-o", "pgid=", "-o", "tpgid=", "-o", "tty=", "-o", "lstart=", "-o", "command="]);
    return result.stdout.split("\n").flatMap((line) => {
      const match = line.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+(-?\d+)\s+(\S+)\s+(\w{3}\s+\w{3}\s+\d+\s+\d\d:\d\d:\d\d\s+\d{4})\s+(.+)$/);
      return match ? [{ pid: match[1], ppid: match[2], pgid: match[3], tpgid: match[4], tty: match[5], start: match[6], command: match[7] }] : [];
    });
  }

  function terminalName(value) {
    return value.replace(/^\/dev\//, "").replace(/^tty/, "");
  }

  async function initialPrompt(pane) {
    const cursor = await checked("tmux", ["display-message", "-p", "-t", pane, "#{cursor_y}|#{cursor_x}|#{pane_current_path}|#{pane_pid}|#{pane_tty}"]);
    const output = await checked("tmux", ["capture-pane", "-p", "-t", pane]);
    const [y, x, cwd, shellPid, tty] = cursor.stdout.trim().split("|");
    const lines = cleanOutput(output.stdout).split("\n");
    if (!/^\d+$/.test(y) || !/^\d+$/.test(x) || !/^\d+$/.test(shellPid)) return null;
    if (cwd !== project || lines.slice(Number(y) + 1).some((line) => line.trim())) return null;
    const current = lines.slice(0, Number(y) + 1).map((line) => line.trimEnd()).join("").trimEnd();
    if (!current.endsWith("Review volunteer submissions before continuing with leaderboard generation? [y/N]:") && !current.endsWith("External volunteer review complete? [y/N]:")) return null;
    if (Number(x) < (lines[Number(y)]?.trimEnd().length ?? 0)) return null;
    return { token: token(output.stdout + cursor.stdout), shellPid, tty };
  }

  async function recoverLegacyPreflight() {
    const panes = await command("tmux", ["list-panes", "-a", "-F", "#{pane_id}|#{pane_current_path}|#{pane_pid}|#{pane_tty}"]);
    if (panes.code !== 0) return false;
    const before = await processSnapshot();
    const collectors = before.filter((item) => /(?:^|\/)python(?:[\d.]+)?\s+/.test(item.command) && /(?:^|\s)(?:\S+\/)?src\/scripts\/collect_evaluation_results\.py(?:\s+--(?:force|no-colour|local-review))*\s*$/.test(item.command));
    const leaves = collectors.filter((item) => !collectors.some((child) => child.ppid === item.pid));
    if (leaves.length !== 1) return false;
    const collector = leaves[0];
    let supervisor = collector;
    while (collectors.some((item) => item.pid === supervisor.ppid)) supervisor = collectors.find((item) => item.pid === supervisor.ppid);
    const uv = before.find((item) => item.pid === supervisor.ppid && /(?:^|\/)uv\s+run\s+python\s+/.test(item.command));
    const make = uv && before.find((item) => item.pid === uv.ppid && /(?:^|\/)(?:gnu)?make\s+(?:force-)?leaderboards\s*$/.test(item.command));
    const shell = make && before.find((item) => item.pid === make.ppid && SHELLS.has(item.command.split(/\s/)[0].split("/").at(-1).replace(/^-/, "")));
    if (!shell || collector.pgid !== make.pgid || uv.pgid !== make.pgid || shell.tpgid !== make.pgid || shell.pgid === make.pgid) return false;
    if (before.some((item) => item.ppid === shell.pid && item.pid !== make.pid)) return false;
    const pane = panes.stdout.split("\n").map((line) => line.split("|")).find((parts) => parts[1] === project && parts[2] === shell.pid && terminalName(parts[3] ?? "") === terminalName(collector.tty));
    if (!pane) return false;
    const original = await initialPrompt(pane[0]);
    if (!original || original.shellPid !== shell.pid || terminalName(original.tty) !== terminalName(collector.tty)) return false;
    const latest = await processSnapshot();
    for (const prior of [shell, make, uv, ...collectors]) {
      const now = latest.find((item) => item.pid === prior.pid);
      if (!now || JSON.stringify(now) !== JSON.stringify(prior)) return false;
    }
    const current = await initialPrompt(pane[0]);
    if (!current || current.token !== original.token) return false;
    await checked("tmux", ["send-keys", "-t", pane[0], "C-c"]);
    const deadline = Date.now() + 5000;
    do {
      const remaining = await processSnapshot();
      const now = remaining.find((item) => item.pid === shell.pid && item.start === shell.start);
      if (now && now.pgid === now.tpgid && !remaining.some((item) => item.pgid === make.pgid || item.ppid === shell.pid)) {
        findings.push("Recovered an existing pipeline at its initial volunteer-review prompt; staged results and the original tmux session were preserved.");
        return true;
      }
      await delay(100);
    } while (Date.now() < deadline);
    throw new Error("Initial preflight was interrupted but its process family has not stopped; no writer or replacement was started.");
  }

  async function pipelinePrepare() {
    requireRunId();
    await assertDecisionCertain();
    if (prepared) return { prepared: true, adopted: Boolean(adoptedPipeline) };
    const legacy = await command("pgrep", ["-fl", "collect_evaluation_results.py|make (force-)?leaderboards|generate_leaderboards.py"]);
    if (![0, 1].includes(legacy.code)) throw new Error("Could not safely inspect legacy collection processes.");
    const legacyLines = legacy.code === 0 ? legacy.stdout.split("\n").filter(Boolean).filter((line) => !line.includes("workflow.mjs") && !line.includes("run.mjs")) : [];
    const snapshot = await runtime(["inspect", "--root", project]);
    if (!Array.isArray(snapshot?.pipelines)) throw new Error("Collection runtime inventory is invalid.");
    const live = snapshot.pipelines.filter((item) => !item.exited);
    if (live.length > 1) throw new Error(`Multiple live collection pipelines require manual resolution: ${live.map((item) => `${item.instance_id} (${item.phase}, pid ${item.pid})`).join("; ")}`);
    if (legacyLines.length && live.length === 0) {
      const recovered = await recoverLegacyPreflight();
      if (!recovered) throw new Error(`Legacy/uninstrumented collection detected; read-only status only, no safe receipt or automatic recovery is available: ${legacyLines.join("; ")}`);
    }
    if (live.length === 1 && live[0].phase === "initial-preflight") {
      if (!(await recoverLegacyPreflight())) throw new Error("Existing initial preflight is not freshly verified; no interruption or adoption was attempted.");
    } else if (live.length === 1) {
      const item = live[0];
      const processes = await processSnapshot();
      const covered = new Set([String(item.pid), String(item.supervisor_pid)]);
      let parent = processes.find((row) => row.pid === String(item.supervisor_pid));
      while (parent && !covered.has(parent.ppid)) {
        covered.add(parent.ppid);
        parent = processes.find((row) => row.pid === parent.ppid);
      }
      let changed = true;
      while (changed) {
        changed = false;
        for (const row of processes) if (covered.has(row.ppid) && !covered.has(row.pid) && Number(row.pgid) === item.pgid) { covered.add(row.pid); changed = true; }
      }
      if (legacyLines.some((line) => !covered.has(line.trim().split(/\s+/)[0]))) throw new Error("An additional unbound results pipeline is active; adoption is blocked.");
      if (item.repo_root !== project) throw new Error(`Live collection belongs to a different repository root: ${item.repo_root}.`);
      const adopted = await runtime(["adopt", "--root", project, "--instance", item.instance_id, "--owner", id, "--owner-pid", String(process.pid)]);
      if (
        adopted?.adopted !== true ||
        adopted.pipeline?.instance_id !== item.instance_id ||
        adopted.pipeline?.owner_run_id !== id ||
        adopted.pipeline?.repo_root !== project ||
        adopted.pipeline?.local_only !== true ||
        adopted.pipeline?.pid !== item.pid ||
        adopted.pipeline?.process_start !== item.process_start
      ) throw new Error("Collection runtime did not confirm the exact requested adoption.");
      adoptedPipeline = adopted.pipeline;
    }
    prepared = true;
    return { prepared: true, adopted: Boolean(adoptedPipeline), pipeline: adoptedPipeline };
  }

  async function assertNoLegacyWriters() {
    await assertDecisionCertain();
    const bound = adoptedPipeline ?? completedAdoption;
    if (bound && (await processSnapshot()).some((item) => Number(item.pgid) === bound.pgid)) throw new Error("Adopted collection process-family members remain; writes are deferred.");
    const result = await command("pgrep", ["-fl", "collect_evaluation_results.py|make (force-)?leaderboards|generate_leaderboards.py"]);
    if (![0, 1].includes(result.code)) throw new Error("Could not safely inspect collection processes.");
    const lines = result.code === 0 ? result.stdout.split("\n").filter(Boolean).filter((line) => !line.includes("workflow.mjs") && !line.includes("run.mjs")) : [];
    if (lines.length) throw new Error(`An active collection or writer process is still present; writes and pipeline start are blocked: ${lines.join("; ")}`);
  }

  async function harvest(write) {
    if (write) await assertNoLegacyWriters();
    await refreshDurableRejections();
    if (decisionUncertain)
      throw new Error("Comment harvest is blocked by an uncertain review decision.");
    const excluded = excludedReviewModels();
    if (excluded.unknown.length)
      throw new Error(
        `Cannot safely exclude unresolved submissions without a trusted model ID: ${excluded.unknown.join(", ")}.`,
      );
    if (write && excluded.models.length && !exclusionPreviewSafe)
      throw new Error(
        "Run an exclusion-filtered harvest preview first to verify existing staging is safe.",
      );
    if (
      write &&
      ownedPipeline &&
      !(await foreground(`${session}-pipeline`)).idle
    )
      throw new Error(
        "Owned pipeline still has a foreground job or writer children; harvest writes are unsafe.",
      );
    if (write && !prepared) throw new Error("Run pipeline-prepare before harvest writes.");
    if (write && adoptedPipeline && !(await adoptedPipelineFinished()))
      throw new Error("Harvest writes are deferred until the adopted collection and writer children finish.");
    if (excluded.models.length) {
      if (write) exclusionHarvestWritten = false;
      else exclusionPreviewSafe = false;
    }
    const args = ["run", "src/scripts/harvest.py"];
    if (write) args.push("--write");
    if (excluded.models.length)
      args.push("--exclude-models", ...excluded.models);
    const result = await checked("uv", args);
    let report;
    try {
      report = JSON.parse(result.stdout);
    } catch {
      throw new Error("Harvester did not return valid JSON.");
    }
    if (report?.ok !== true) {
      exclusionPreviewSafe = false;
      const error = new Error(
        `Harvester reported failure or omitted its success marker: ${JSON.stringify(report)}`,
      );
      error.details = report;
      throw error;
    }
    if (!write && excluded.models.length) exclusionPreviewSafe = true;
    if (write && excluded.models.length) exclusionHarvestWritten = true;
    if (write) workRevision++;
    return report;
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
      !/no server running|no sessions|error connecting to .+No such file or directory/i.test(sessions.stderr)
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
    if (!SHELLS.has(shell.stdout.trim().split("/").at(-1).replace(/^-/, ""))) {
      await tmux(["kill-session", "-t", name]);
      throw new Error("Owned tmux pane did not start in an ordinary shell.");
    }
    ownedSession = true;
    // Login shells can still be running startup children after new-session returns.
    const readyBy = Date.now() + 10000;
    let idleSince;
    do {
      if ((await foreground(name)).idle) {
        idleSince ??= Date.now();
        if (Date.now() - idleSince >= 500) return name;
      } else {
        idleSince = undefined;
      }
      await delay(100);
    } while (Date.now() < readyBy);
    throw new Error("Owned shell startup did not become idle; no command was sent.");
  }

  async function startWatcher(name) {
    // Watch only this marked session and close it after 60s of verified idle shell.
    const script = `session=$1 marker=$2; idle_since=; while tmux has-session -t "$session" 2>/dev/null; do marked=$(tmux show-option -qv -t "$session" @pi_agent 2>/dev/null); [[ $marked == "$marker" ]] || exit 0; attached=$(tmux display-message -pt "$session" '#{session_attached}' 2>/dev/null) || exit 0; panes=$(tmux list-panes -s -t "$session" -F '#{pane_pid} #{pane_current_command}' 2>/dev/null) || exit 0; idle=1; [[ $attached == 0 && -n $panes ]] || idle=0; while read -r pid shell; do case $shell in sh|bash|zsh|fish|dash|ksh|mksh|tcsh|csh|nu) ;; *) idle=0;; esac; status=$(ps -p "$pid" -o pgid= -o tpgid= -o comm=) || idle=0; read -r pgid fg comm <<< "$status"; comm=\${comm##*/}; comm=\${comm#-}; [[ $pgid == "$fg" && $comm == "$shell" ]] || idle=0; pgrep -P "$pid" >/dev/null 2>&1; [[ $? == 1 ]] || idle=0; done <<< "$panes"; if [[ $idle == 1 ]]; then [[ -n $idle_since ]] || idle_since=$SECONDS; if (( SECONDS-idle_since >= 60 )); then tmux has-session -t "$session" 2>/dev/null || exit 0; tmux show-option -qv -t "$session" @pi_agent 2>/dev/null | grep -Fxq "$marker" || exit 0; tmux kill-session -t "$session"; exit 0; fi; else idle_since=; fi; sleep 5; done`;
    const child = exec("bash", ["-c", script, "watcher", name, marker], {
      cwd: project,
      stdio: "ignore",
      detached: true,
    });
    child.on?.("error", (error) =>
      findings.push(`Idle watcher could not start: ${error.message}`),
    );
    child.unref?.();
  }

  async function verifyOwned(name, options) {
    if (
      !ownedSession ||
      (name !== `${session}-pipeline` && name !== `${session}-preview`)
    )
      throw new Error("Session is not owned by this workflow.");
    const result = await checked(
      "tmux",
      ["show-option", "-qv", "-t", name, "@pi_agent"],
      options,
    );
    if (result.stdout.trim() !== marker)
      throw new Error("Session ownership marker changed; no keys were sent.");
  }

  async function foreground(name, options) {
    await verifyOwned(name, options);
    const pid = await tmux(
      ["display-message", "-pt", `${name}:0.0`, "#{pane_pid}"],
      options,
    );
    if (!/^\d+$/.test(pid.stdout.trim()))
      throw new Error("Cannot identify pane shell.");
    const result = await checked(
      "ps",
      ["-p", pid.stdout.trim(), "-o", "pgid=", "-o", "tpgid=", "-o", "comm="],
      options,
    );
    const [pgid, tpgid, ...comm] = result.stdout.trim().split(/\s+/);
    if (
      !/^\d+$/.test(pgid) ||
      !/^\d+$/.test(tpgid) ||
      Number(tpgid) < 1 ||
      !SHELLS.has(comm.join(" ").split("/").at(-1).replace(/^-/, ""))
    )
      throw new Error(
        "Cannot verify the owned shell foreground process group.",
      );
    const children = await command("pgrep", ["-P", pid.stdout.trim()], options);
    if (![0, 1].includes(children.code))
      throw new Error("Cannot inspect shell writer children.");
    return {
      idle: pgid === tpgid && children.code === 1,
      child: pgid !== tpgid && children.code === 0,
    };
  }

  async function sendOwned(name, text) {
    if (!ownedSession || !name.startsWith(session))
      throw new Error(
        "Refusing to type into a session not owned by this workflow.",
      );
    await verifyOwned(name);
    await tmux(["send-keys", "-t", `${name}:0.0`, "-l", text]);
    await tmux(["send-keys", "-t", `${name}:0.0`, "Enter"]);
  }

  async function capture(name) {
    if (!ownedSession || !name.startsWith(session))
      throw new Error("Session is not owned by this workflow.");
    await verifyOwned(name);
    const result = await checked("tmux", [
      "capture-pane",
      "-J",
      "-pt",
      `${name}:0.0`,
      "-S",
      "-80",
    ]);
    return cleanOutput(result.stdout);
  }

  async function pipelineStart() {
    requireRunId();
    await assertNoLegacyWriters();
    if (!prepared) throw new Error("Run pipeline-prepare before starting a collection pipeline.");
    if (adoptedPipeline) {
      if (!(await adoptedPipelineFinished())) throw new Error("An adopted collection is still running or has not completed safely.");
      completedAdoption = await adoptionReceipt();
      await assertAdoptionScope(completedAdoption);
      adoptedPipeline = null;
    }
    if (decisionUncertain)
      throw new Error("Uncertain review decision blocks pipeline restart.");
    const name = `${session}-pipeline`;
    const existing = await command("tmux", ["has-session", "-t", name]);
    if (existing.code === 0) {
      if (!(await foreground(name)).idle)
        throw new Error(
          "Previously owned shell is not idle or has writer children.",
        );
    } else {
      if (
        !/no server running|no sessions|can't find|cannot find|error connecting to .+No such file or directory/i.test(
          existing.stderr,
        )
      )
        throw new Error("Cannot verify pipeline session availability.");
      await createOwnedShell("pipeline");
    }
    if (!(await foreground(name)).idle)
      throw new Error("Pipeline shell is not idle or has writer children.");
    await mkdir(state, { recursive: true });
    await rm(collectorReport, { force: true });
    attempt = `EUROEVAL_EXIT_${randomUUID().replaceAll("-", "")}`;
    const commandText = `EUROEVAL_RESULTS_LOCAL_REVIEW=1 EUROEVAL_RESULTS_REPORT_PATH=${shellQuote(collectorReport)} make leaderboards; printf '\\n${attempt}:%s\\n' "$?"`;
    ownedPipeline = true;
    attemptWorkRevision = workRevision;
    await sendOwned(name, commandText);
    pausedPipelineStopped = false;
    await startWatcher(name);
    // A shell may still be idle just after send-keys; wait for the launch.
    const outcome = await waitForPrompt(10000);
    return { session: name, ...outcome };
  }

  async function waitForPrompt(timeout = 2500) {
    const deadline = Date.now() + timeout;
    let current;
    do {
      current = await inspectPipeline();
      if (!["idle", "running"].includes(current.state)) return current;
      await delay(100);
    } while (Date.now() < deadline);
    return current;
  }

  async function adoptedTerminal() {
    const item = await adoptionReceipt();
    if (!item.live || item.exited || item.phase === "production" || !item.tty) return null;
    const panes = await checked("tmux", ["list-panes", "-a", "-F", "#{pane_id}|#{pane_current_path}|#{pane_pid}|#{pane_tty}"]);
    const matches = panes.stdout.split("\n").map((line) => line.split("|")).filter((pane) => pane[1] === project && terminalName(pane[3] ?? "") === terminalName(item.tty));
    if (matches.length !== 1) return null;
    const pane = matches[0];
    const processes = await processSnapshot();
    const child = processes.find((row) => row.pid === String(item.pid));
    const shell = processes.find((row) => row.pid === pane[2]);
    if (!child || !shell || Number(child.pgid) !== item.pgid || child.tpgid !== child.pgid || shell.tpgid !== child.pgid || shell.pgid === child.pgid) return null;
    const cursor = await checked("tmux", ["display-message", "-p", "-t", pane[0], "#{cursor_y}|#{cursor_x}|#{pane_current_path}|#{pane_pid}|#{pane_tty}"]);
    const output = await checked("tmux", ["capture-pane", "-p", "-t", pane[0]]);
    const [y, x, cwd, pid, tty] = cursor.stdout.trim().split("|");
    const lines = cleanOutput(output.stdout).split("\n");
    if (!/^\d+$/.test(y) || !/^\d+$/.test(x) || cwd !== project || pid !== pane[2] || tty !== pane[3] || lines.slice(Number(y) + 1).some((line) => line.trim()) || Number(x) < (lines[Number(y)]?.trimEnd().length ?? 0)) return null;
    const joined = await checked("tmux", ["capture-pane", "-J", "-p", "-t", pane[0]]);
    const final = await adoptionReceipt();
    const latest = await processSnapshot();
    const currentChild = latest.find((row) => row.pid === child.pid);
    const currentShell = latest.find((row) => row.pid === shell.pid);
    if (!final.live || final.exited || final.phase === "production" || !currentChild || !currentShell || JSON.stringify(currentChild) !== JSON.stringify(child) || JSON.stringify(currentShell) !== JSON.stringify(shell)) return null;
    return { pane: pane[0], output: cleanOutput(joined.stdout), token: token(output.stdout + cursor.stdout + joined.stdout) };
  }

  async function inspectPipeline() {
    if (adoptedPipeline) {
      const item = await adoptionReceipt();
      if (item.exited) return { state: item.exit_code === 0 && item.phase === "completed" && item.local_only && item.report?.status === "completed" ? "completed" : "failed", exit_code: item.exit_code, report: item.report, instance_id: item.instance_id };
      const terminal = await adoptedTerminal();
      const prompt = terminal ? discoverPrompt(terminal.output) : null;
      if (prompt && prompt.prompt_kind !== "external-review") return { state: "waiting", ...prompt, prompt_token: terminal.token, instance_id: item.instance_id, output: terminal.output.slice(-6000) };
      return { state: "running", phase: item.phase, instance_id: item.instance_id, local_only: item.local_only };
    }
    if (!ownedPipeline || !attempt)
      throw new Error("No pipeline owned by this workflow.");
    const name = `${session}-pipeline`;
    const output = await capture(name);
    const job = await foreground(name);
    const details = { output: output.slice(-6000) };
    // Never treat a prompt in scrollback as an active foreground prompt.
    if (job.idle) {
      const exit = output.match(
        new RegExp(`(?:^|\\n)${attempt}:(\\d+)(?:\\n|$)`),
      );
      if (exit) {
        const report = await readCollectionReport();
        if (Number(exit[1]) !== 0)
          return {
            state: "failed",
            exit_code: Number(exit[1]),
            report,
            ...details,
          };
        if (report?.status === "completed")
          return { state: "completed", exit_code: 0, report, ...details };
        return {
          state: report?.status === "blocked" ? "blocked" : "failed",
          exit_code: 0,
          report,
          blocker: "No successful collection report for this attempt.",
          ...details,
        };
      }
      return { state: "idle", ...details };
    }
    if (!job.child)
      return {
        state: "blocked",
        blocker:
          "Shell has writer children but no verified foreground pipeline.",
        ...details,
      };
    const prompt = discoverPrompt(output);
    if (prompt)
      return {
        state: "waiting",
        ...prompt,
        prompt_token: token(output),
        ...details,
      };
    const tail = output.split("\n").at(-1) ?? "";
    if (/[?:]\s*$|\[[^\]]+\]\s*$/.test(tail))
      return {
        state: "blocked",
        blocker: "Unknown active prompt; no response is permitted.",
        ...details,
      };
    return { state: "running", ...details };
  }

  async function adoptionReceipt() {
    const bound = adoptedPipeline ?? completedAdoption;
    if (!bound) throw new Error("No adopted collection is bound to this workflow.");
    const snapshot = await runtime(["inspect", "--root", project, "--instance", bound.instance_id]);
    const item = snapshot?.pipelines?.find((candidate) => candidate.instance_id === bound.instance_id);
    if (!item || item.repo_root !== project || item.owner_run_id !== id || item.owner_pid !== process.pid || item.owner_start !== bound.owner_start || item.pid !== bound.pid || item.process_start !== bound.process_start || item.supervisor_pid !== bound.supervisor_pid || item.supervisor_start !== bound.supervisor_start || item.local_only !== true) throw new Error("Adopted collection identity, owner, or irreversible local-only receipt changed.");
    return item;
  }

  async function adoptedPipelineFinished() {
    if (!adoptedPipeline) return true;
    const item = await adoptionReceipt();
    return Boolean(item.exited && item.exit_code === 0 && item.phase === "completed" && item.report?.status === "completed");
  }

  async function assertAdoptionScope(item) {
    await refreshDurableRejections();
    const excluded = excludedReviewModels();
    if (!reviewListed || [...listedSubmissions].some((sid) => !reviewedSubmissions.has(sid)) || excluded.unknown.length) throw new Error("List and show all pending volunteer submissions before completing adopted work.");
    if (!Array.isArray(item.consumed_manual_models)) throw new Error("Adopted collection lacks its consumed manual-model inventory.");
    const conflicts = item.consumed_manual_models.filter((model) => excluded.models.includes(exclusionModelId(model)));
    if (conflicts.length) throw new Error("Adopted collection consumed excluded or unresolved manual results; manual resolution is required: " + conflicts.join(", "));
  }

  async function assertDecisionCertain() {
    try {
      await lstat(decisionJournal);
    } catch (error) {
      if (error.code === "ENOENT") return;
      throw error;
    }
    decisionUncertain = true;
    throw new Error("An earlier terminal review decision has an uncertain durable outcome; do not retry it automatically.");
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
    const current = await inspectPipeline();
    if (
      current.state !== "waiting" ||
      current.prompt_kind !== "external-review"
    )
      throw new Error(
        "Pipeline is not paused at the recognised external-review prompt.",
      );
    await verifyPrompt(current);
    await tmux(["send-keys", "-t", `${name}:0.0`, "C-c"]);
    const deadline = Date.now() + 5000;
    do {
      if ((await foreground(name)).idle) {
        ownedPipeline = false;
        pausedPipelineStopped = true;
        attempt = null;
        return { state: "stopped-paused", session: name };
      }
      await delay(100);
    } while (Date.now() < deadline);
    throw new Error(
      "Owned foreground job or writer children remain after Ctrl-C; writes and restart are unsafe.",
    );
  }

  async function reviewList() {
    await refreshDurableRejections();
    const result = await checked("uv", [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
      "list",
    ]);
    const output = cleanOutput(result.stdout + result.stderr);
    const submissions = new Set(
      [
        ...output.matchAll(/^([A-Za-z0-9][A-Za-z0-9._-]{0,100})\s+issue=/gm),
      ].map((match) => match[1]),
    );
    if (
      !output.split("\n").includes("Pending volunteer submissions:") ||
      (!submissions.size &&
        !output.split("\n").includes("No pending volunteer submissions found."))
    )
      throw new Error(
        "Review list did not contain the documented pending-submission markers; no all-clear was inferred.",
      );
    reviewListed = true;
    listedSubmissions = submissions;
    for (const sid of listedSubmissions) observedSubmissions.add(sid);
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
    const output = cleanOutput(result.stdout + result.stderr);
    const fingerprint = output.match(
      /^Approval plan fingerprint:\s*([a-f0-9]{32,128})$/im,
    )?.[1];
    const modelId = output.match(/^Model: ([^\r\n]+)$/m)?.[1];
    if (
      !fingerprint ||
      !modelId ||
      !output.split("\n").includes(`Submission: ${sid}`)
    )
      throw new Error(
        "Review show lacked the documented submission, trusted model ID, or approval-plan markers; no decision is permitted.",
      );
    reviewedSubmissions.add(sid);
    submissionModels.set(sid, exclusionModelId(modelId));
    lastShown.set(sid, { fingerprint, output, at: Date.now(), modelId });
    return { submission_id: sid, output, fingerprint: fingerprint ?? null };
  }

  async function reviewDecision(action, input) {
    await assertDecisionCertain();
    await assertNoLegacyWriters();
    if (adoptedPipeline && !(await adoptedPipelineFinished())) throw new Error("Terminal review decisions are deferred until the adopted collection finishes.");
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
    if (
      !Array.isArray(input.reasons) ||
      input.reasons.length === 0 ||
      input.reasons.length > 20 ||
      input.reasons.some(
        (reason) =>
          typeof reason !== "string" ||
          reason.trim().length < 8 ||
          reason.length > 500,
      )
    )
      throw new Error(
        "Both approval and rejection require useful recorded evidence reasons with citations.",
      );
    if (
      action === "review-approve" &&
      (!shown.fingerprint || input.plan_fingerprint !== shown.fingerprint)
    )
      throw new Error(
        "Approval requires the exact fingerprint from the latest show.",
      );
    // Re-download the content-bound plan immediately before the terminal command.
    // Compare its fingerprint, not incidental transport/progress logging.
    await reviewShow(sid);
    const fresh = lastShown.get(sid);
    if (fresh.fingerprint !== shown.fingerprint)
      throw new Error(
        "Review evidence or plan changed; inspect the fresh show before deciding.",
      );
    const reviewer = await checked("gh", ["api", "user", "--jq", ".login"]);
    const login = reviewer.stdout.trim();
    if (!/^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$/.test(login))
      throw new Error("Could not verify a valid GitHub reviewer login.");
    const args = [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
      "--reviewer",
      login,
      action === "review-approve" ? "approve" : "reject",
      sid,
    ];
    if (action === "review-approve")
      args.push("--plan-fingerprint", shown.fingerprint);
    args.push(
      ...input.reasons.flatMap((reason) => ["--reason", reason.trim()]),
      "--quiet",
    );
    await mkdir(resolve(project, ".pi/euroeval-results"), { recursive: true, mode: 0o700 });
    await writeFile(decisionJournal, JSON.stringify({ run_id: id, submission_id: sid, action, fingerprint: shown.fingerprint }), { flag: "wx", mode: 0o600 });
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
    await rm(decisionJournal);
    if (action === "review-approve") workRevision++;
    decisions.set(sid, {
      outcome: action === "review-approve" ? "accepted" : "rejected",
      reasons: input.reasons,
      modelId: submissionModels.get(sid),
    });
    lastShown.delete(sid);
    return {
      submission_id: sid,
      outcome: action === "review-approve" ? "accepted" : "rejected",
      output: result.stdout + result.stderr,
    };
  }

  async function readPublic(url) {
    let parsed = safePublicUrl(url);
    const signal = actionSignal
      ? AbortSignal.any([actionSignal, AbortSignal.timeout(10000)])
      : AbortSignal.timeout(10000);
    let response;
    try {
      for (let redirects = 0; ; redirects++) {
        signal.throwIfAborted();
        response = await fetchImpl(parsed, {
          redirect: "manual",
          credentials: "omit",
          signal,
          headers: { "user-agent": "EuroEval-results-review/1.0" },
        });
        if (![301, 302, 303, 307, 308].includes(response.status)) break;
        await response.body?.cancel();
        if (redirects >= 5)
          throw new Error("Public evidence redirect limit exceeded.");
        const location = response.headers?.get("location");
        if (!location)
          throw new Error("Public evidence redirect has no destination.");
        // Never forward credentials, and reapply the exact HTTPS host allowlist
        // to every hop, including standard Hub /resolve -> /api/resolve-cache.
        parsed = safePublicUrl(new URL(location, parsed).href);
      }
      if (!response.ok)
        throw new Error(`Public evidence returned HTTP ${response.status}.`);
      const reader = response.body?.getReader();
      let text = "";
      let truncated = false;
      if (!reader && typeof response.text === "function") {
        const bytes = Buffer.from(await response.text());
        text = bytes.subarray(0, MAX_WEB_BYTES).toString("utf8");
        truncated = bytes.length > MAX_WEB_BYTES;
      }
      if (reader) {
        let size = 0;
        const decoder = new TextDecoder();
        try {
          while (true) {
            signal.throwIfAborted();
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = value.subarray(0, MAX_WEB_BYTES - size);
            text += decoder.decode(chunk, { stream: true });
            size += chunk.length;
            if (size >= MAX_WEB_BYTES) {
              truncated = true;
              await reader.cancel();
              break;
            }
          }
          text += decoder.decode();
        } finally {
          reader.releaseLock();
        }
      }
      signal.throwIfAborted();
      return { url: parsed.href, status: response.status, text, truncated };
    } catch (error) {
      throw new Error(
        `Public evidence request failed safely: ${error.message}`,
      );
    }
  }

  async function canonicalResults(input) {
    const model = input.model_id == null ? null : plainModelId(input.model_id);
    const prefix =
      input.model_prefix == null ? null : String(input.model_prefix).trim();
    const dataset = input.dataset == null ? null : String(input.dataset).trim();
    for (const [name, value, max] of [
      ["model_id", model, 300],
      ["model_prefix", prefix, 300],
      ["dataset", dataset, 200],
    ]) {
      if (
        value !== null &&
        (!value || value.length > max || /[\0\r\n]/.test(value))
      )
        throw new Error(`Invalid ${name}.`);
    }
    if (model && prefix)
      throw new Error(
        "Use model_id for exact records or model_prefix for comparator discovery, not both.",
      );
    let base;
    try {
      // Only the results root may be an intentional shared read-only symlink.
      base = await realpath(resolve(project, "results"));
    } catch (error) {
      if (error.code === "ENOENT")
        return { records: [], models: [], omitted_count: 0, skipped_files: 0 };
      throw error;
    }
    const records = [];
    const models = new Set();
    let matched = 0;
    let recordBytes = 0;
    let skipped = 0;
    async function walk(dir, depth) {
      const entries = (await readdir(dir, { withFileTypes: true })).sort(
        (a, b) => a.name.localeCompare(b.name),
      );
      for (const entry of entries) {
        if (entry.isSymbolicLink()) {
          skipped++;
          continue;
        }
        const path = resolve(dir, entry.name);
        if (entry.isDirectory()) {
          if (depth < 4) await walk(path, depth + 1);
          else skipped++;
        } else if (entry.isFile() && entry.name.endsWith(".json")) {
          try {
            const info = await lstat(path);
            if (
              !info.isFile() ||
              info.size > 2_000_000 ||
              (await realpath(path)) !== path
            ) {
              skipped++;
              continue;
            }
            const raw = await readFile(path, "utf8");
            const value = JSON.parse(raw);
            if (!value || typeof value !== "object" || Array.isArray(value)) {
              skipped++;
              continue;
            }
            const names = [
              value.model_info?.id,
              value.model_info?.name,
              value.model_id,
              value.model,
            ]
              .filter((v) => typeof v === "string")
              .map(plainModelId);
            const recordDataset =
              value.eval_library?.additional_details?.dataset ?? value.dataset;
            if (dataset && recordDataset !== dataset) continue;
            if (
              model
                ? !names.includes(model)
                : prefix && !names.some((name) => name.startsWith(prefix))
            )
              continue;
            if (!model) {
              for (const name of names)
                if (name && (!prefix || name.startsWith(prefix)))
                  models.add(name);
              continue;
            }
            matched++;
            if (
              records.length < 50 &&
              recordBytes + Buffer.byteLength(raw) <= 1_000_000
            ) {
              records.push(value); // Retain original split/shot metadata verbatim.
              recordBytes += Buffer.byteLength(raw);
            }
          } catch (error) {
            if (
              !["SyntaxError"].includes(error.name) &&
              !["ENOENT", "EACCES", "ELOOP"].includes(error.code)
            )
              throw error;
            skipped++;
          }
        }
      }
    }
    await walk(base, 0);
    const names = [...models].sort();
    return {
      ...(model ? { model_id: model } : {}),
      ...(prefix ? { model_prefix: prefix } : {}),
      ...(dataset ? { dataset } : {}),
      records,
      ...(model ? {} : { models: names.slice(0, 100) }),
      omitted_count: model
        ? matched - records.length
        : Math.max(0, names.length - 100),
      skipped_files: skipped,
    };
  }

  async function verifyPrompt(input) {
    const name = `${session}-pipeline`;
    const current = await inspectPipeline();
    if (
      current.state !== "waiting" ||
      current.prompt !== input.prompt ||
      current.prompt_token !== input.prompt_token
    )
      throw new Error(
        "The current prompt changed or shell returned; no response was sent.",
      );
    // Check foreground ownership first, then exact latest output at the last
    // possible moment. Tokens cover the entire capture, not an old prompt suffix.
    if (!(await foreground(name)).child)
      throw new Error(
        "Pipeline is not the foreground job; no response was sent.",
      );
    const latest = await capture(name);
    if (
      token(latest) !== input.prompt_token ||
      discoverPrompt(latest)?.prompt !== input.prompt
    )
      throw new Error("Prompt changed; no response was sent.");
    if (!(await foreground(name)).child)
      throw new Error("Shell returned; no response was sent.");
    return current;
  }

  async function answerPrompt(input) {
    if (adoptedPipeline) {
      if (decisionUncertain) throw new Error("Uncertain review decision blocks prompt answers.");
      const current = await inspectPipeline();
      if (current.state !== "waiting" || current.prompt_kind === "external-review" || current.prompt !== input.prompt || current.prompt_token !== input.prompt_token || !current.choices.includes(input.answer)) throw new Error("The adopted metadata prompt or foreground process changed; no response was sent.");
      const fresh = await adoptedTerminal();
      if (!fresh || fresh.token !== input.prompt_token || discoverPrompt(fresh.output)?.prompt !== input.prompt) throw new Error("Adopted prompt changed; no response was sent.");
      const value = { yes: "y", no: "n", null: "0", base: "1", instruction_tuned: "2", reasoning: "3" }[input.answer];
      await checked("tmux", ["send-keys", "-t", fresh.pane, "-l", "--", value]);
      await checked("tmux", ["send-keys", "-t", fresh.pane, "Enter"]);
      return { state: "answered", answer: input.answer };
    }
    if (!ownedPipeline && !decisionUncertain) throw new Error("No pipeline owned by this workflow.");
    if (decisionUncertain)
      throw new Error(
        "An uncertain review decision blocks pipeline continuation.",
      );
    const current = await verifyPrompt(input);
    if (!current.choices.includes(input.answer))
      throw new Error(
        "Answer is not one of the structured choices for the active prompt.",
      );
    if (
      current.prompt_kind === "external-review" &&
      input.answer === "yes" &&
      (!reviewListed ||
        [...listedSubmissions].some((sid) => !reviewedSubmissions.has(sid)))
    )
      throw new Error(
        "List and show every pending submission before confirming review.",
      );
    if (current.prompt_kind === "external-review" && input.answer === "yes") {
      await refreshDurableRejections();
      const excluded = excludedReviewModels();
      if (excluded.unknown.length)
        throw new Error(
          `External review cannot continue without trusted model IDs for: ${excluded.unknown.join(", ")}.`,
        );
      if (excluded.models.length && !exclusionHarvestWritten)
        throw new Error(
          "For rejected or pending reviews, stop at the pause, verify/write the exclusion-filtered comment harvest, restart the pipeline, and list/show all currently pending submissions before confirming.",
        );
      if (
        !reviewListed ||
        [...listedSubmissions].some((sid) => !reviewedSubmissions.has(sid))
      )
        throw new Error(
          "List and show every pending submission before confirming review.",
        );
    }
    const value = {
      yes: "y",
      no: "n",
      null: "0",
      base: "1",
      instruction_tuned: "2",
      reasoning: "3",
    }[input.answer];
    await sendOwned(`${session}-pipeline`, value);
    return { state: "answered", answer: input.answer };
  }

  async function launchPreview() {
    const diagnosis = await checked("terminal-notifier", ["-diagnose"]);
    const settings = diagnosis.stdout + diagnosis.stderr;
    if (!/authorization\s+authorized/.test(settings) || !/alerts\s+enabled/.test(settings) || !/alert style\s+alerts \(stay until dismissed\)/.test(settings)) {
      throw new Error("Sticky notifications are required. Enable terminal-notifier notifications with Alerts (stay until dismissed) in macOS System Settings, then retry; no temporary banner was sent.");
    }
    const sessions = await command("tmux", [
      "list-sessions",
      "-F",
      "#{session_name}",
    ]);
    if (
      sessions.code !== 0 &&
      !/no server running|no sessions|error connecting to .+No such file or directory/i.test(sessions.stderr)
    )
      throw new Error("Cannot verify existing tmux sessions.");
    const port = await freePort();
    const name = await createOwnedShell("preview");
    await sendOwned(
      name,
      `pnpm run dev --host 127.0.0.1 --port ${port} --strictPort`,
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
    if (decisionUncertain)
      throw new Error(
        "Cannot finalize after an uncertain terminal review decision.",
      );
    if ((!ownedPipeline || !attempt) && !adoptedPipeline)
      throw new Error("Cannot finalize without an owned pipeline or a verified adopted collection.");
    await assertNoLegacyWriters();
    if (workRevision > attemptWorkRevision && workRevision > 0) throw new Error("Accepted work or harvest writes require a new successful serialized collection before finalization.");
    const adoption = adoptedPipeline || completedAdoption ? await adoptionReceipt() : null;
    if (adoption) await assertAdoptionScope(adoption);
    let collection = adoptedPipeline ? adoption.report : await readCollectionReport();
    if (completedAdoption && collection?.status === "completed") {
      const reports = [adoption.report, collection];
      collection = { status: "completed", has_new_results: reports.some((report) => report.has_new_results), newly_added_models: [...new Set(reports.flatMap((report) => report.newly_added_models ?? []))], updated_models: [...new Set(reports.flatMap((report) => report.updated_models ?? []))] };
    }
    if (adoptedPipeline && !(await adoptedPipelineFinished())) throw new Error("Adopted collection has not exited successfully with a completed local-only report.");
    if (!collection || collection.status !== "completed")
      throw new Error(
        "Cannot finalize without a successful collection report for this run.",
      );
    if (ownedPipeline && !adoptedPipeline) {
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
        ...reviewFindings(),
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
      ],
      ...(preview ? { dev_server_url: preview.dev_server_url } : {}),
      sticky_alert_verified: Boolean(preview),
      errors,
      run_id: id,
    };
    await writeRunReport(final);
    finalReport = final;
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
        case "pipeline-prepare":
          return await pipelinePrepare();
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
        case "report":
          return finalReport ?? progressReport();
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
    } catch (error) {
      findings.push(
        `${input.action} failed: ${String(error.message).slice(0, 2000)}`,
      );
      errors.push({
        action: input.action,
        message: String(error.message),
        ...(error.details ? { details: error.details } : {}),
      });
      throw error;
    } finally {
      actionSignal = undefined;
      if (!finalReport && /^[A-Za-z0-9._-]{1,100}$/.test(id ?? ""))
        await writeRunReport(progressReport());
    }
  }

  async function writeRunReport(report) {
    await mkdir(state, { recursive: true });
    const temp = `${reportPath}.${randomUUID()}.tmp`;
    await writeFile(temp, `${JSON.stringify(report, null, 2)}\n`, {
      mode: 0o600,
    });
    await rename(temp, reportPath);
  }

  function progressReport() {
    return {
      status:
        decisionUncertain || reviewFindings().length || errors.length
          ? "blocked"
          : "running",
      run_id: id,
      has_new_results: false,
      newly_added_models: [],
      updated_models: [],
      findings: [...findings, ...reviewFindings()],
      errors,
    };
  }

  async function refreshDurableRejections() {
    const result = await checked("uv", [
      "run",
      "python",
      "src/scripts/review_volunteer_results.py",
      "--no-colour",
      "excluded-models",
    ]);
    let modelIds;
    try {
      modelIds = JSON.parse(result.stdout);
    } catch {
      throw new Error("Review exclusions did not return valid JSON.");
    }
    if (
      !Array.isArray(modelIds) ||
      modelIds.some((model) => typeof model !== "string" || !model.trim())
    )
      throw new Error("Review exclusions returned an invalid model inventory.");
    durableRejectedModels.clear();
    for (const model of modelIds) {
      const normalized = exclusionModelId(model);
      if (!normalized)
        throw new Error("Review exclusions contained an invalid model ID.");
      durableRejectedModels.add(normalized);
    }
  }

  function excludedReviewModels() {
    const ids = new Set([...observedSubmissions, ...decisions.keys()]);
    const models = new Set(durableRejectedModels);
    const unknown = [];
    for (const sid of ids) {
      if (decisions.get(sid)?.outcome === "accepted") continue;
      const model = submissionModels.get(sid) ?? decisions.get(sid)?.modelId;
      if (!model) unknown.push(sid);
      else models.add(model);
    }
    return { models: [...models].sort(), unknown };
  }

  function reviewFindings() {
    const ids = new Set([...observedSubmissions, ...decisions.keys()]);
    return [...ids].flatMap((sid) => {
      const decision = decisions.get(sid);
      if (decision?.outcome === "accepted") return [];
      const model =
        decision?.modelId ?? submissionModels.get(sid) ?? "unknown model";
      const rationale = decision?.reasons?.join("; ")
        ?? "No terminal decision recorded; manual review is required";
      return [
        `Volunteer submission ${sid} (${model}): ${decision?.outcome ?? "pending manual review"}; ${rationale}. Staged audit evidence retained.`,
      ];
    });
  }

  async function close() {
    closed = true;
    // Collection processes are durable user work and must survive workflow shutdown.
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
function plainModelId(value) {
  // Match the public Python records.plain_model_id contract without executing
  // Python or importing its private helpers: anchors and split/shot notes only.
  return String(value)
    .trim()
    .replace(/^<a\s[^>]*>(.*?)<\/a>$/i, "$1")
    .replace(/\s*\((?:zero-shot|val)(?:,\s*(?:zero-shot|val))*\)$/, "");
}

function exclusionModelId(value) {
  return plainModelId(value).split(/[@#]/, 1)[0].toLowerCase();
}
function cleanOutput(text) {
  return stripVTControlCharacters(text)
    .replaceAll("\r", "")
    .replace(/\s+$/, "");
}
function discoverPrompt(output) {
  const tail = output.split("\n").at(-1) ?? "";
  const patterns = [
    ["external-review", /External volunteer review complete\? \[y\/N\]:$/],
    [
      "commercial-license",
      /Is .+ commercially licensed\?(?: \(https:\/\/hf\.co\/[^)]+\))? \[y\/n\]$/,
    ],
    [
      "trained-from-scratch",
      /Was .+ trained from scratch\?\s*(?:\(https:\/\/hf\.co\/[^)]+\))? \[y\/n\]$/,
    ],
    [
      "generative-type",
      /What is the generative type of .+\?(?: \(https:\/\/hf\.co\/[^)]+\))? \[0=null, 1=base, 2=instruction_tuned, 3=reasoning\]$/,
    ],
    [
      "missing-url-removal",
      /Could not find a URL for model .+\. Do you want to remove it from the results\? \(y\/n\):$/,
    ],
    [
      "canary-removal",
      /Remove .+ from the leaderboards due to the canary result\? \[Y\/n\]$/,
    ],
    [
      "core-model-update",
      /Core model list (?:has never been generated|is \d+ days old|timestamp is unparseable)\. Refresh now\? \[y\/N\]:$/,
    ],
  ];
  for (const [kind, pattern] of patterns) {
    const match = tail.match(pattern);
    if (match)
      return {
        prompt: match[0],
        prompt_kind: kind,
        choices:
          kind === "generative-type"
            ? ["null", "base", "instruction_tuned", "reasoning"]
            : ["yes", "no"],
      };
  }
  return null;
}
function token(text) {
  return createHash("sha256").update(text).digest("hex");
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
