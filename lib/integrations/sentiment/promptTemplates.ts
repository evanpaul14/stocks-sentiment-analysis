export function buildSentimentPrompt(
  companyName: string,
  articleTitle: string,
  articleDescription: string
): string {
  return `Analyze the sentiment (positive, negative, or neutral) of this news article strictly in reference to the company ${companyName}.

Title: ${articleTitle}
Description: ${articleDescription}

Do not assume anything not explicitly stated in the title or description.
Respond with only one word and nothing else: positive, negative, or neutral.`;
}

export type SentimentLabel = "positive" | "negative" | "neutral";

const LABELS: SentimentLabel[] = ["positive", "negative", "neutral"];

/** Choice criteria for the structured classifiers (Jev, Gemini Decision), kept identical so
 * the two are interchangeable. */
export const SENTIMENT_CRITERIA: Record<SentimentLabel, string> = {
  positive:
    "Good news for the stock: beats, upgrades, growth, buy recommendations, milestones",
  negative:
    "Bad news for the stock: drops, downgrades, sell recommendations, warnings, misses",
  neutral:
    "Routine or factual with no clear price impact, such as insider or fund holding changes, or mixed signals",
};

/** Narrows a structured classifier's `choice` to a label; null for anything else. */
export function toSentimentLabel(choice: unknown): SentimentLabel | null {
  return LABELS.includes(choice as SentimentLabel) ? (choice as SentimentLabel) : null;
}

/**
 * Extracts a clean sentiment label from a raw LLM response — handles a
 * plain word, punctuation, a JSON-wrapped value, or free text containing
 * one of the three words.
 */
export function extractSentimentLabel(raw: string | null | undefined): SentimentLabel | null {
  if (!raw) return null;
  const cleaned = raw.trim().toLowerCase();

  const bareWord = cleaned.replace(/[^a-z]/g, "");
  if (LABELS.includes(bareWord as SentimentLabel)) {
    return bareWord as SentimentLabel;
  }

  try {
    const parsed = JSON.parse(raw);
    const candidate =
      typeof parsed === "string"
        ? parsed
        : parsed?.sentiment ?? parsed?.label ?? parsed?.value;
    if (typeof candidate === "string") {
      const normalized = candidate.trim().toLowerCase();
      if (LABELS.includes(normalized as SentimentLabel)) {
        return normalized as SentimentLabel;
      }
    }
  } catch {
    // not JSON, fall through to regex search
  }

  for (const label of LABELS) {
    if (new RegExp(`\\b${label}\\b`).test(cleaned)) return label;
  }

  return null;
}
