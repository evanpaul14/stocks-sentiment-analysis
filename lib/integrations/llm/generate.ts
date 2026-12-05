import { llm7Client, llm7Model } from "./llm7Client";
import { envNumber } from "@/lib/utils/env";
import { cloudflareAiEnabled, runCloudflareChat } from "@/lib/integrations/cloudflareAi";

/** Default for both normal and `long` generations; CLOUDFLARE_LONG_TEXT_MODEL can split them. */
const DEFAULT_CLOUDFLARE_TEXT_MODEL = "@cf/google/gemma-4-26b-a4b-it";
const DEFAULT_CLOUDFLARE_TEXT_TIMEOUT_SECONDS = 30;
const DEFAULT_LLM7_TIMEOUT_SECONDS = 20;
const DEFAULT_GOOGLE_TEXT_MODEL = "gemma-4-26b-a4b-it";
const DEFAULT_GOOGLE_TEXT_TIMEOUT_SECONDS = 30;

export interface ChatMessage {
  role: "system" | "user";
  content: string;
}

export interface GenerateTextOptions {
  messages: ChatMessage[];
  temperature: number;
  maxTokens: number;
  /** Used in log lines, e.g. "movement insight for AAPL". */
  label: string;
  /** Longer outputs use CLOUDFLARE_LONG_TEXT_MODEL when it is set. */
  long?: boolean;
  /**
   * How long to wait on LLM7 before failing over to Cloudflare. Latency-sensitive
   * callers (user-facing pages) pass a small value; batch jobs use the default.
   */
  llm7TimeoutMs?: number;
  /** Try Cloudflare first and fall back to LLM7 (default is LLM7 first). */
  preferCloudflare?: boolean;
  /** Overrides how long to wait on the Cloudflare fallback. */
  cloudflareTimeoutMs?: number;
  /** Overrides how long to wait on Google AI Studio (the Cloudflare backup). */
  googleTimeoutMs?: number;
}

/** Epoch ms until which LLM7 is skipped, set when it answers 429 with a wait time. */
let llm7BlockedUntil = 0;

/** Reads the wait from a 429: the Retry-After header, else "retry in N seconds" in the message. */
function parseRetryAfterMs(error: unknown): number | null {
  const err = error as { status?: number; message?: string; headers?: Headers | Record<string, string> };
  if (err?.status !== 429) return null;
  const h = err.headers;
  const header =
    h && typeof (h as Headers).get === "function"
      ? (h as Headers).get("retry-after")
      : (h as Record<string, string> | undefined)?.["retry-after"];
  const fromHeader = header ? Number(header) : NaN;
  if (Number.isFinite(fromHeader) && fromHeader > 0) return fromHeader * 1000;
  const match = err.message?.match(/retry in (\d+(?:\.\d+)?)\s*seconds?/i);
  return match ? Number(match[1]) * 1000 : null;
}

function googleEnabled(): boolean {
  return Boolean(process.env.GOOGLE_API_KEY);
}

/** True if at least one text-generation provider (LLM7, Cloudflare or Google) is configured. */
export function llmAvailable(): boolean {
  return Boolean(llm7Client) || cloudflareAiEnabled() || googleEnabled();
}

async function generateWithCloudflare(opts: GenerateTextOptions): Promise<string | null> {
  return runCloudflareChat({
    label: opts.label,
    model: opts.long
      ? (process.env.CLOUDFLARE_LONG_TEXT_MODEL ?? DEFAULT_CLOUDFLARE_TEXT_MODEL)
      : (process.env.CLOUDFLARE_TEXT_MODEL ?? DEFAULT_CLOUDFLARE_TEXT_MODEL),
    timeoutMs:
      opts.cloudflareTimeoutMs ??
      envNumber("CLOUDFLARE_TEXT_TIMEOUT_SECONDS", DEFAULT_CLOUDFLARE_TEXT_TIMEOUT_SECONDS) * 1000,
    messages: opts.messages,
    temperature: opts.temperature,
    maxTokens: opts.maxTokens,
  });
}

/** Same Gemma 4 26B model as Cloudflare, served by Google AI Studio (Gemini API). */
async function generateWithGoogle(opts: GenerateTextOptions): Promise<string | null> {
  const model = process.env.GOOGLE_TEXT_MODEL ?? DEFAULT_GOOGLE_TEXT_MODEL;
  const timeoutMs =
    opts.googleTimeoutMs ??
    envNumber("GOOGLE_TEXT_TIMEOUT_SECONDS", DEFAULT_GOOGLE_TEXT_TIMEOUT_SECONDS) * 1000;
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`;

  // Gemma on the Gemini API doesn't reliably accept systemInstruction, so the
  // system prompt is prepended to the user turn instead.
  const prompt = opts.messages.map((m) => m.content).join("\n\n");

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "x-goog-api-key": process.env.GOOGLE_API_KEY!,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: {
          temperature: opts.temperature,
          maxOutputTokens: opts.maxTokens,
          // Gemma 4 thinks by default and burns maxOutputTokens on it before
          // answering. "minimal" turns it off (thinkingBudget isn't supported).
          thinkingConfig: { thinkingLevel: "minimal" },
        },
      }),
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!response.ok) {
      console.error(`[google] ${opts.label} failed with ${response.status}`);
      return null;
    }
    const data = await response.json();
    // Skip any reasoning parts; only the answer text is wanted.
    const parts: { text?: string; thought?: boolean }[] =
      data?.candidates?.[0]?.content?.parts ?? [];
    const text = parts
      .filter((p) => !p.thought && typeof p.text === "string")
      .map((p) => p.text)
      .join("")
      .trim();
    if (text) return text;
    console.error(`[google] ${opts.label} returned empty content`);
    return null;
  } catch (error) {
    console.error(`[google] ${opts.label} errored`, error);
    return null;
  }
}

async function generateWithLlm7(opts: GenerateTextOptions): Promise<string | null> {
  if (!llm7Client || Date.now() < llm7BlockedUntil) return null;
  try {
    // maxRetries: 0 — the SDK's default retries would stack on top of the
    // timeout before we ever reach the fallback provider.
    const response = await llm7Client.chat.completions.create(
      {
        model: llm7Model,
        temperature: opts.temperature,
        max_tokens: opts.maxTokens,
        messages: opts.messages,
      },
      {
        timeout: opts.llm7TimeoutMs ?? DEFAULT_LLM7_TIMEOUT_SECONDS * 1000,
        maxRetries: 0,
      }
    );
    const content = response.choices[0]?.message?.content?.trim();
    if (content) return content;
    console.error(`[llm7] ${opts.label} returned empty content`);
  } catch (error) {
    const waitMs = parseRetryAfterMs(error);
    if (waitMs) {
      llm7BlockedUntil = Date.now() + waitMs;
      console.warn(
        `[llm7] rate limited; skipping LLM7 for ${Math.round(waitMs / 1000)}s (until ${new Date(llm7BlockedUntil).toISOString()})`
      );
    } else {
      console.error(`[llm7] ${opts.label} failed`, error);
    }
  }
  return null;
}

/**
 * Generates text with LLM7 then Cloudflare Workers AI (or Cloudflare first when
 * `preferCloudflare` is set). Google AI Studio (same Gemma model) is the backup
 * for Cloudflare and runs right after it. Each provider is tried in order until
 * one returns text. Returns null if none did, so callers can use their own
 * templated fallback.
 */
export async function generateText(opts: GenerateTextOptions): Promise<string | null> {
  const cloudflare = async () => (cloudflareAiEnabled() ? generateWithCloudflare(opts) : null);
  const google = async () => (googleEnabled() ? generateWithGoogle(opts) : null);
  const llm7 = () => generateWithLlm7(opts);
  const providers = opts.preferCloudflare ? [cloudflare, google, llm7] : [llm7, cloudflare, google];
  for (const [i, provider] of providers.entries()) {
    if (i > 0) console.warn(`[llm] falling back to provider ${i + 1} for ${opts.label}`);
    const result = await provider();
    if (result) return result;
  }
  return null;
}
