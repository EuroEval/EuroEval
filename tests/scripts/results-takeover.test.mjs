import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import test from "node:test";
import { createResultsWorkflow } from "../../.pi/extensions/euroeval-results/workflow.mjs";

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

test("legacy running collection is reported without sending terminal input", async () => {
  const keystrokes = [];
  const workflow = createResultsWorkflow({
    root: process.cwd(),
    runId: "takeover-test",
    exec: fixture((program, args) => {
      if (program === "pgrep") return { stdout: "500 make leaderboards\n" };
      if (program === "uv") return { stdout: '{"pipelines":[]}\n' };
      if (program === "tmux" && args[0] === "list-panes")
        return { stdout: "" };
      if (program === "ps") return { stdout: "" };
      if (program === "tmux" && args[0] === "send-keys")
        keystrokes.push(args.at(-1));
      throw new Error(`Unexpected command: ${program} ${args.join(" ")}`);
    }),
  });
  try {
    await assert.rejects(
      workflow.execute({ action: "pipeline-prepare" }),
      /Legacy|read-only|recovery/i,
    );
    assert.deepEqual(keystrokes, []);
  } finally {
    await workflow.close();
  }
});
