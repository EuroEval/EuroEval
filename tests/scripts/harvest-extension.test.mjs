import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";
import { fileURLToPath } from "node:url";

const typeboxModule = `
const schema = (type, options = {}) => ({ type, ...options });
export const Type = {
  Object: (properties, options) => schema("object", { properties, ...options }),
  Optional: (item) => ({ ...item, optional: true }),
  Union: (items) => schema("union", { anyOf: items }),
  Literal: (constValue) => schema(typeof constValue, { const: constValue }),
  Array: (items) => schema("array", { items }),
  Integer: (options) => schema("integer", options),
};
`;
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === "typebox") {
      return {
        url: `data:text/javascript,${encodeURIComponent(typeboxModule)}`,
        shortCircuit: true,
      };
    }
    return nextResolve(specifier, context);
  },
});

const extensionUrl = new URL(
  "../../.pi/extensions/euroeval-results/index.ts",
  import.meta.url,
);
const { default: register } = await import(extensionUrl.href);

function createPi(execResult) {
  const tools = [];
  const messages = [];
  const calls = [];
  return {
    tools,
    messages,
    calls,
    registerTool(tool) {
      tools.push(tool);
    },
    async exec(command, args, options) {
      calls.push({ command, args, options });
      return execResult;
    },
    sendMessage(message, options) {
      messages.push({ message, options });
    },
  };
}

test("registers the tool and queues a bounded preview follow-up", async () => {
  const pi = createPi({ code: 0, stdout: "preview report", stderr: "" });
  register(pi);
  assert.equal(pi.tools.length, 1);
  const tool = pi.tools[0];
  assert.equal(tool.label, "Collect EuroEval results");
  assert.equal(tool.executionMode, "sequential");

  const result = await tool.execute("call", {}, undefined, undefined, {});
  assert.equal(result.isError, false);
  assert.equal(pi.calls[0].command, "uv");
  assert.deepEqual(pi.calls[0].args, ["run", "src/scripts/harvest.py"]);
  assert.equal(
    pi.calls[0].options.cwd,
    fileURLToPath(new URL("../../..", extensionUrl)),
  );
  assert.equal(pi.messages.length, 1);
  assert.equal(pi.messages[0].options.deliverAs, "followUp");
  assert.equal(pi.messages[0].options.triggerTurn, true);
});

test("preserves explicit write selection and does not queue a workflow", async () => {
  const pi = createPi({ code: 0, stdout: "written", stderr: "" });
  register(pi);
  const tool = pi.tools[0];
  await tool.execute(
    "call",
    { mode: "write", issue_numbers: [17, 18] },
    undefined,
    undefined,
    {},
  );
  assert.deepEqual(pi.calls[0].args, [
    "run",
    "src/scripts/harvest.py",
    "--write",
    "--issue-numbers",
    "17",
    "18",
  ]);
  assert.equal(pi.messages.length, 0);
});

test("returns bounded errors without queueing the review workflow", async () => {
  const pi = createPi({ code: 1, stdout: "x".repeat(20_000), stderr: "" });
  register(pi);
  const result = await pi.tools[0].execute(
    "call",
    {},
    undefined,
    undefined,
    {},
  );
  assert.equal(result.isError, true);
  assert.ok(result.content[0].text.length <= 12_050);
  assert.equal(pi.messages.length, 0);
});
