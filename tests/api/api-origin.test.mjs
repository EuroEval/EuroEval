import test from "node:test";
import assert from "node:assert/strict";
import { createServer } from "vite";

async function loadApiUrl({ production, configuredOrigin }) {
  const define = {
    "import.meta.env.PROD": JSON.stringify(production),
    "import.meta.env.VITE_API_ORIGIN":
      configuredOrigin === undefined
        ? "undefined"
        : JSON.stringify(configuredOrigin),
  };
  const vite = await createServer({
    configFile: false,
    define,
    server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  });
  try {
    return (await vite.ssrLoadModule("/src/frontend/services/api.ts")).apiUrl;
  } finally {
    await vite.close();
  }
}

test("production defaults to the official API and accepts its configured origin", async () => {
  for (const configuredOrigin of [undefined, "https://api.euroeval.com"]) {
    const apiUrl = await loadApiUrl({ production: true, configuredOrigin });
    assert.equal(
      apiUrl("/api/issues?state=open&page=2"),
      "https://api.euroeval.com/api/issues?state=open&page=2",
    );
  }
});

test("production rejects nonofficial origins and URL components", async () => {
  for (const configuredOrigin of [
    "not a URL",
    "https://other.example",
    "https://user:password@api.euroeval.com",
    "https://api.euroeval.com/api",
  ]) {
    const apiUrl = await loadApiUrl({ production: true, configuredOrigin });
    assert.throws(() => apiUrl("/api/issues"), Error);
  }
});

test("development accepts only local loopback origins", async () => {
  for (const configuredOrigin of [
    "http://localhost:3000",
    "http://127.0.0.1:8000",
    "http://[::1]:9000",
  ]) {
    const apiUrl = await loadApiUrl({ production: false, configuredOrigin });
    assert.equal(apiUrl("/api/issues"), `${configuredOrigin}/api/issues`);
  }

  const apiUrl = await loadApiUrl({
    production: false,
    configuredOrigin: "https://api.euroeval.com",
  });
  assert.throws(() => apiUrl("/api/issues"), Error);
});
