import test from "node:test";
import assert from "node:assert/strict";
import { apiUrl } from "../../src/frontend/services/api.ts";

test("frontend API URLs always target the official API origin", () => {
  for (const path of [
    "/api/issues?state=open&page=2",
    "/api/submit-evaluation",
    "/api/hall-of-fame",
    "/api/issues?_=123",
  ]) {
    assert.equal(apiUrl(path), `https://api.euroeval.com${path}`);
  }
});
