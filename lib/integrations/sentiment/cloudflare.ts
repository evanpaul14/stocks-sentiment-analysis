import { runCloudflareChat } from "@/lib/integrations/cloudflareAi";
import { envNumber } from "@/lib/utils/env";
import { buildSentimentPrompt, extractSentimentLabel, type SentimentLabel } from "./promptTemplates";

const DEFAULT_MODEL = "@cf/google/gemma-4-26b-a4b-it";
const DEFAULT_TIMEOUT_SECONDS = 3;

/**
 * Last-resort sentiment classifier. Returns null on any failure (timeout,
 * HTTP error, unparseable response) so the caller can report the failure.
 * No retries, fail fast.
 */
export async function classifyWithCloudflare(
  companyName: string,
  articleTitle: string,
  articleDescription: string
): Promise<SentimentLabel | null> {
  const raw = await runCloudflareChat({
    label: "sentiment classification (no more fallbacks)",
    model: process.env.CLOUDFLARE_SENTIMENT_MODEL ?? DEFAULT_MODEL,
    timeoutMs: envNumber("CLOUDFLARE_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS) * 1000,
    messages: [
      { role: "system", content: "You are a stock expert" },
      {
        role: "user",
        content: buildSentimentPrompt(companyName, articleTitle, articleDescription),
      },
    ],
  });
  return extractSentimentLabel(raw);
}
