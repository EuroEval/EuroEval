import path from "node:path";
import { pathToFileURL } from "node:url";

const root = process.env.LEGACY_BROKER_ROOT;
if (!root) throw new Error("LEGACY_BROKER_ROOT is required");
const route = process.env.LEGACY_BROKER_ROUTE;
const redisUrl = process.env.UPSTASH_REDIS_REST_URL;
const nativeFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const target = typeof input === "string" ? input : input.url;
  if (target !== redisUrl) throw new Error(`Blocked legacy outbound request: ${target}`);
  return nativeFetch(input, init);
};
const handler = (await import(pathToFileURL(path.join(root, route)).href)).default;
const input = JSON.parse(await new Promise((resolve, reject) => {
  let body = "";
  process.stdin.setEncoding("utf8");
  process.stdin.on("data", (chunk) => { body += chunk; });
  process.stdin.on("end", () => resolve(body));
  process.stdin.on("error", reject);
}));
const response = await handler(new Request("http://legacy.test", {
  method: "POST",
  headers: input.headers,
  body: JSON.stringify(input.body),
}));
console.log(JSON.stringify({ status: response.status, body: await response.json() }));
