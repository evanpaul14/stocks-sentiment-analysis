import type { SentimentVerdict } from "@/lib/stock/getArticleSentiments";

const VERDICT_COLORS: Record<SentimentVerdict["label"], string> = {
  Bullish: "var(--color-chart-1)",
  Bearish: "var(--color-destructive-text)",
  Neutral: "var(--color-muted-foreground)",
};

export function SentimentVerdictBadge({ verdict }: { verdict: SentimentVerdict }) {
  return (
    <span
      className="punched inline-block w-fit px-4 py-1.5 font-serif text-base font-extrabold text-background"
      style={{ backgroundColor: VERDICT_COLORS[verdict.label] }}
    >
      {verdict.label} news sentiment
    </span>
  );
}
