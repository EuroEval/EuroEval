import test, { after } from "node:test";
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { createServer } from "vite";

const vite = await createServer({
  configFile: false,
  resolve: { alias: { "@": resolve("src/frontend") } },
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
});
after(() => vite.close());
const { parseCell, parseLeaderboard } = await vite.ssrLoadModule(
  "/src/frontend/leaderboard.ts",
);

test("numeric interval cells retain endpoints and sort by point estimate", () => {
  assert.deepEqual(parseCell("2.00 [1.50, 2.80]", "number"), {
    html: "2.00 [1.50, 2.80]",
    text: "2.00 [1.50, 2.80]",
    sortKey: 2,
  });
  assert.equal(parseCell("2.00 ± 0.50", "number").sortKey, 2);
  assert.equal(parseCell("?", "number").sortKey, Number.POSITIVE_INFINITY);

  const table = parseLeaderboard(
    'task,~~~sentiment~~~\nModel,Score\norg/later,"2.00 [1.50, 2.80]"\norg/earlier,"1.00 [0.50, 1.50]"',
  );
  assert.equal(table.rows[0].cells[1].text, "2.00 [1.50, 2.80]");
  assert.equal(table.rows[0].cells[1].sortKey, 2);
  assert.equal(table.rows[1].cells[1].text, "1.00 [0.50, 1.50]");
  assert.equal(table.rows[1].cells[1].sortKey, 1);
});
