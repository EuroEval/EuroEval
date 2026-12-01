import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";
import { fileURLToPath } from "node:url";

const typeboxModule = `
const schema = (type, options = {}) => ({ type, ...options });
export const Type = {
  Object: (properties, options) => schema("object", { properties, ...options }),
};
`;
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "typebox") {
      return { url: `data:text/javascript,${encodeURIComponent(typeboxModule)}`, shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
});

const extensionUrl = new URL("../../.pi/extensions/euroeval-results/index.ts", import.meta.url);
const { default: register } = await import(extensionUrl.href);

function createPi(execResult) {
  const tools = [];
  const calls = [];
  return {
    tools,
    calls,
    registerTool(tool) { tools.push(tool); },
    async exec(command, args, options) {
      calls.push({ command, args, options });
      return execResult;
    },
  };
}

test("runs the isolated workflow once and returns its completion summary", async () => {
  const pi = createPi({ code: 0, stdout: JSON.stringify({ status: "completed" }), stderr: "" });
  register(pi);
  assert.equal(pi.tools.length, 1);
  const tool = pi.tools[0];
  assert.equal(tool.label, "Collect EuroEval results");
  assert.equal(tool.executionMode, "sequential");

  const result = await tool.execute("call", {}, undefined, undefined, { model: { provider: "local", id: "model" } });
  assert.equal(result.isError, false);
  assert.equal(pi.calls.length, 1);
  assert.equal(pi.calls[0].args[0], fileURLToPath(new URL("./run.mjs", extensionUrl)));
  assert.deepEqual(pi.calls[0].args.slice(1), ["--model", "openai-codex/gpt-6-luna"]);
  assert.equal(pi.calls[0].command, "node");
  assert.equal(pi.calls[0].options.cwd, fileURLToPath(new URL("../../..", extensionUrl)));
  assert.match(result.content[0].text, /completed/);
});

test("returns workflow failures as tool errors", async () => {
  const pi = createPi({ code: 1, stdout: "x".repeat(20_000), stderr: "" });
  register(pi);
  const result = await pi.tools[0].execute("call", {}, undefined, undefined, {});
  assert.equal(result.isError, true);
  assert.ok(result.content[0].text.length <= 12_000);
});
