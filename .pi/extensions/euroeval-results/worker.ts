/** Fixed, narrowly scoped actions available to the isolated results worker. */
import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createResultsWorkflow } from "./workflow.mjs";

const workflow = createResultsWorkflow();
const Parameters = Type.Object(
  {
    action: Type.Union([
      Type.Literal("harvest-preview"),
      Type.Literal("harvest-write"),
      Type.Literal("pipeline-start"),
      Type.Literal("pipeline-inspect"),
      Type.Literal("pipeline-stop-paused"),
      Type.Literal("review-list"),
      Type.Literal("review-show"),
      Type.Literal("review-approve"),
      Type.Literal("review-reject"),
      Type.Literal("read-public"),
      Type.Literal("canonical-results"),
      Type.Literal("answer-prompt"),
      Type.Literal("finalize"),
      Type.Literal("finding"),
      Type.Literal("report"),
    ]),
    submission_id: Type.Optional(Type.String({ maxLength: 101 })),
    plan_fingerprint: Type.Optional(Type.String({ maxLength: 128 })),
    reasons: Type.Optional(
      Type.Array(Type.String({ maxLength: 500 }), { maxItems: 20 }),
    ),
    url: Type.Optional(Type.String({ maxLength: 2048 })),
    model_id: Type.Optional(Type.String({ maxLength: 300 })),
    dataset: Type.Optional(Type.String({ maxLength: 200 })),
    prompt: Type.Optional(Type.String({ maxLength: 100 })),
    prompt_token: Type.Optional(Type.String({ maxLength: 256 })),
    answer: Type.Optional(
      Type.Union([Type.Literal("yes"), Type.Literal("no")]),
    ),
    text: Type.Optional(Type.String({ maxLength: 1000 })),
    findings: Type.Optional(
      Type.Array(Type.String({ maxLength: 1000 }), { maxItems: 100 }),
    ),
  },
  { additionalProperties: false },
);

export default function register(pi: ExtensionAPI) {
  pi.registerTool({
    name: "euroeval_results_step",
    label: "EuroEval results step",
    description: "Perform one fixed, safe EuroEval results workflow step.",
    parameters: Parameters,
    executionMode: "sequential",
    async execute(_id, params, signal) {
      try {
        const result = await workflow.execute(params, signal);
        return {
          content: [{ type: "text", text: JSON.stringify(result) }],
          isError: false,
        };
      } catch (error) {
        const message =
          error instanceof Error ? error.message : "Workflow step failed.";
        return {
          content: [{ type: "text", text: message.slice(0, 12000) }],
          isError: true,
        };
      }
    },
  });
  pi.on("session_shutdown", () => workflow.close());
}
