/** The three article sentiment labels: the one definition shared by the DB schema,
 * the classifiers and the UI. Kept dependency-free so client components can import it. */
export const SENTIMENT_LABELS = ["positive", "negative", "neutral"] as const;

export type SentimentLabel = (typeof SENTIMENT_LABELS)[number];

export function isSentimentLabel(value: unknown): value is SentimentLabel {
  return SENTIMENT_LABELS.includes(value as SentimentLabel);
}
