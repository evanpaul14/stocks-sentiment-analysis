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

const clients = new Map<Browser, Impit>();

function clientFor(browser: Browser): Impit {
  let client = clients.get(browser);
  if (!client) {
    client = new Impit({ browser, timeout: REQUEST_TIMEOUT_MS });
    clients.set(browser, client);
  }
  return client;
}

function randomProfile(): Browser {
  return PROFILES[Math.floor(Math.random() * PROFILES.length)];
}

/** GETs `url` impersonating a random real browser; throws on a non-2xx status. */
export async function browserFetchText(
  url: string,
  headers: Record<string, string> = {}
): Promise<string> {
  const browser = randomProfile();
  const response = await clientFor(browser).fetch(url, {
    headers: { "Accept-Language": "en-US,en;q=0.9", ...headers },
  });
  if (!response.ok) {
    throw new Error(`${url} responded ${response.status} (as ${browser})`);
  }
  return response.text();
}
