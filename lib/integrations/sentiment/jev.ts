import { envNumber } from "@/lib/utils/env";
import { SENTIMENT_CRITERIA, toSentimentLabel, type SentimentLabel } from "./promptTemplates";

const ENDPOINT = "https://api.typesafe.ai/v1/systemone";
const DEFAULT_MODEL = "jev-latest";
const DEFAULT_TIMEOUT_SECONDS = 3;

function isEnabled(): boolean {
  return Boolean(process.env.TYPESAFE_API_KEY);
}

export interface JevArticle {
  title: string;
  description?: string;
}

/**
 * Primary sentiment classifier (TypeSafe Jev). Classifies several articles about one company
 * in a single request: the company goes in `state` once, and each article's title/description
 * goes in its own choice question, so articles can't influence each other's answers.
 * Returns one entry per input article (null where Jev gave no usable answer), or null for the
 * whole batch on any request failure, so the caller can fall back to the per-article
 * Gemini Decision/Cloudflare path. No retries, fail fast.
 */
export async function classifyBatchWithJev(
  companyName: string,
  articles: JevArticle[]
): Promise<(SentimentLabel | null)[] | null> {
  if (!isEnabled() || articles.length === 0) return null;

  const questions: Record<string, unknown> = {};
  articles.forEach((article, i) => {
    const articleText = article.description
      ? `Title: ${article.title}\nDescription: ${article.description}`
      : `Title: ${article.title}`;
    questions[`article_${i}`] = {
      type: "choice",
      instructions: `What is the sentiment of this article toward the price outlook of \`company\`?\n\n${articleText}`,
      criteria: SENTIMENT_CRITERIA,
    };
  });

  try {
    const response = await fetch(ENDPOINT, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${process.env.TYPESAFE_API_KEY}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        model: process.env.TYPESAFE_MODEL ?? DEFAULT_MODEL,
        // Only the company is shared; each article lives inside its own question.
        state: { company: companyName },
        questions,
      }),
      signal: AbortSignal.timeout(
        envNumber("TYPESAFE_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS) * 1000
      ),
    });

    if (!response.ok) {
      console.warn(
        `[jev] batch sentiment request failed with ${response.status}, falling back to per-article classification`
      );
      return null;
    }

    const data = await response.json();
    return articles.map((_, i) => toSentimentLabel(data?.answers?.[`article_${i}`]?.choice));
  } catch (error) {
    console.warn("[jev] batch sentiment request errored, falling back to per-article classification", error);
    return null;
  }
}
