const warned = new Set<string>();

/**
 * Reads a numeric env var, falling back to `fallback` when it's unset, blank or not a finite
 * number. A bare `Number(process.env.X ?? d)` turns a typo like "30m" into NaN, which silently
 * breaks whatever uses it (a NaN TTL makes TtlCache entries never expire), so a bad value is
 * logged once and ignored instead.
 */
export function envNumber(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw == null || raw.trim() === "") return fallback;
  const value = Number(raw);
  if (Number.isFinite(value)) return value;
  if (!warned.has(name)) {
    warned.add(name);
    console.warn(`[env] ${name}=${JSON.stringify(raw)} is not a number; using ${fallback}`);
  }
  return fallback;
}
