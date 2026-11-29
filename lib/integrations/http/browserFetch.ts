import { Impit, type Browser } from "impit";

/**
 * Recent desktop browser profiles to impersonate. impit (the Node analogue of
 * Python's curl_cffi) reproduces each browser's TLS ClientHello, HTTP/2
 * settings and default headers — including a User-Agent that matches the
 * fingerprint — so requests look like a real browser at every layer, not just
 * the UA string. Don't override User-Agent per request: a Chrome UA on a
 * Firefox TLS fingerprint is a stronger bot signal than no spoofing at all.
 */
const PROFILES: Browser[] = ["chrome142", "chrome151", "firefox144", "firefox158"];

const REQUEST_TIMEOUT_MS = 10_000;

/** A non-2xx response. `retryAfterMs` is parsed from the Retry-After header when present. */
export class HttpStatusError extends Error {
  constructor(
    readonly url: string,
    readonly status: number,
    readonly retryAfterMs: number | null,
    detail: string
  ) {
    super(`${url} responded ${status} (${detail})`);
    this.name = "HttpStatusError";
  }
}

function parseRetryAfter(value: string | null): number | null {
  if (!value) return null;
  const seconds = Number(value);
  if (Number.isFinite(seconds)) return Math.max(0, seconds * 1000);
  const date = Date.parse(value);
  return Number.isNaN(date) ? null : Math.max(0, date - Date.now());
}

const clients = new Map<string, Impit>();

function clientFor(browser: Browser, proxyUrl?: string): Impit {
  const key = `${browser}|${proxyUrl ?? ""}`;
  let client = clients.get(key);
  if (!client) {
    client = new Impit({ browser, timeout: REQUEST_TIMEOUT_MS, proxyUrl });
    clients.set(key, client);
  }
  return client;
}

function randomProfile(): Browser {
  return PROFILES[Math.floor(Math.random() * PROFILES.length)];
}

export interface BrowserFetchOptions {
  headers?: Record<string, string>;
  /** e.g. `socks5://127.0.0.1:40000` (Cloudflare WARP in proxy mode). */
  proxyUrl?: string;
}

/**
 * GETs `url` impersonating a random real browser. Throws `HttpStatusError` on
 * a non-2xx status; network/proxy failures throw impit's own errors.
 */
export async function browserFetchText(
  url: string,
  { headers = {}, proxyUrl }: BrowserFetchOptions = {}
): Promise<string> {
  const browser = randomProfile();
  const response = await clientFor(browser, proxyUrl).fetch(url, {
    headers: { "Accept-Language": "en-US,en;q=0.9", ...headers },
  });
  if (!response.ok) {
    throw new HttpStatusError(
      url,
      response.status,
      parseRetryAfter(response.headers.get("retry-after")),
      `as ${browser}${proxyUrl ? " via proxy" : ""}`
    );
  }
  return response.text();
}
