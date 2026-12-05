/** Cloudflare Workers AI chat calls, shared by text generation and sentiment classification. */

export interface CloudflareChatMessage {
  role: "system" | "user";
  content: string;
}

export interface CloudflareChatOptions {
  model: string;
  messages: CloudflareChatMessage[];
  timeoutMs: number;
  temperature?: number;
  maxTokens?: number;
  /** Used in log lines, e.g. "movement insight for AAPL". */
  label: string;
}

export function cloudflareAiEnabled(): boolean {
  return Boolean(process.env.CLOUDFLARE_ACCOUNT_ID && process.env.CLOUDFLARE_API_TOKEN);
}

/**
 * Runs one chat completion and returns the trimmed text, or null on any failure (not
 * configured, timeout, HTTP error, empty or unrecognized response). No retries.
 */
export async function runCloudflareChat(opts: CloudflareChatOptions): Promise<string | null> {
  if (!cloudflareAiEnabled()) return null;
  const url = `https://api.cloudflare.com/client/v4/accounts/${process.env.CLOUDFLARE_ACCOUNT_ID}/ai/run/${opts.model}`;

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.CLOUDFLARE_API_TOKEN}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        messages: opts.messages,
        ...(opts.temperature != null ? { temperature: opts.temperature } : {}),
        ...(opts.maxTokens != null ? { max_tokens: opts.maxTokens } : {}),
        // Gemma is a reasoning model: without this it spends max_tokens on
        // reasoning_content and returns empty content. Ignored by non-reasoning models.
        chat_template_kwargs: { enable_thinking: false },
      }),
      signal: AbortSignal.timeout(opts.timeoutMs),
    });
    if (!response.ok) {
      console.warn(`[cloudflare] ${opts.label} failed with ${response.status}`);
      return null;
    }
    const data = await response.json();
    // Older models return result.response; newer ones use OpenAI-style choices.
    const raw =
      data?.result?.response ??
      data?.result?.choices?.[0]?.message?.content ??
      data?.result?.output ??
      null;
    return typeof raw === "string" && raw.trim() ? raw.trim() : null;
  } catch (error) {
    console.warn(`[cloudflare] ${opts.label} errored`, error);
    return null;
  }
}
