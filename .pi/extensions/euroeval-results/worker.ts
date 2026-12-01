/** Fixed, narrowly scoped actions available to the isolated results worker. */
import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createResultsWorkflow } from "./workflow.mjs";

const workflow = createResultsWorkflow();
const Parameters = Type.Object(
  { action: Type.Union([
    Type.Literal("harvest-preview"),
    Type.Literal("harvest-write"),
    Type.Literal("report"),
  ]) },
  { additionalProperties: false },
);

export default function register(pi: ExtensionAPI) {
  pi.registerTool({
    name: "euroeval_results_step",
    label: "EuroEval results step",
    description: "Perform one fixed, safe EuroEval results workflow step.",
    parameters: Parameters,
    executionMode: "sequential",
    async execute(_id, { action }, signal) {
      try {
        const result = await workflow.execute(action, signal);
        return { content: [{ type: "text", text: result }], isError: false };
      } catch (error) {
        const message = error instanceof Error ? error.message : "Workflow step failed.";
        return { content: [{ type: "text", text: message.slice(0, 12000) }], isError: true };
      }
    },
  });
  pi.on("session_shutdown", () => workflow.close());
}
