const API_ORIGIN = "https://api.euroeval.com";
const configuredOrigin = import.meta.env?.VITE_API_ORIGIN;

function resolveApiOrigin(configured: string | undefined): string {
  if (!configured) return API_ORIGIN;
  const url = new URL(configured);
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.pathname !== "/" ||
    url.search ||
    url.hash
  ) {
    throw new Error(
      "VITE_API_ORIGIN must be an HTTP origin without URL components.",
    );
  }
  if (import.meta.env.PROD && url.origin !== API_ORIGIN) {
    throw new Error(
      "Production API requests must use https://api.euroeval.com.",
    );
  }
  if (
    !import.meta.env.PROD &&
    !["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)
  ) {
    throw new Error(
      "VITE_API_ORIGIN may only override development with a local origin.",
    );
  }
  return url.origin;
}

export function apiUrl(path: `/api/${string}`): string {
  return new URL(path, resolveApiOrigin(configuredOrigin)).toString();
}
