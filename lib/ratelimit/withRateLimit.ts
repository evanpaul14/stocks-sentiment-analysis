import { NextResponse, type NextRequest } from "next/server";
import { getLimiter } from "./tokenBucket";

export interface RateLimitOptions {
  /** Unique name for this route's quota bucket. */
  routeName: string;
  limit: number;
  windowMs: number;
}

/**
 * Caddy appends the connecting peer's address to any existing
 * X-Forwarded-For rather than replacing it, so the *last* entry is the one
 * our trusted reverse proxy actually observed — the client can freely set
 * earlier entries (or the whole header) to whatever it wants, so those
 * can't be trusted for rate-limit keying.
 */
export function getClientIp(request: { headers: Headers }): string {
  const forwardedFor = request.headers.get("x-forwarded-for");
  if (!forwardedFor) return "unknown";
  const parts = forwardedFor.split(",").map((part) => part.trim());
  return parts[parts.length - 1] || "unknown";
}

/**
 * Wraps a route handler with an in-memory per-IP token bucket. The reverse
 * proxy in front of this process (nginx/Caddy) must set x-forwarded-for.
 */
export function withRateLimit<Context = unknown>(
  options: RateLimitOptions,
  handler: (request: NextRequest, context: Context) => Promise<Response>
) {
  const limiter = getLimiter(options.routeName, options.limit, options.windowMs);

  // Generic over the route's context so dynamic routes keep their typed `params`
  // (Next.js validates exported handler signatures) without casting at each call site.
  return async (request: NextRequest, context: Context): Promise<Response> => {
    const key = `${options.routeName}:${getClientIp(request)}`;
    if (!limiter.consume(key)) {
      return NextResponse.json(
        { error: "Too many requests" },
        { status: 429 }
      );
    }
    return handler(request, context);
  };
}
