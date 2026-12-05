import { describe, expect, it } from "vitest";
import { buildSentimentPrompt, extractSentimentLabel, toSentimentLabel } from "./promptTemplates";
import { stripHtml } from "@/lib/integrations/news/types";
import { isTickerLike } from "@/lib/integrations/news/alpacaNews";

describe("extractSentimentLabel", () => {
  it.each([
    ["positive", "positive"],
    ["  Negative.  ", "negative"],
    ["NEUTRAL!", "neutral"],
    ['"positive"', "positive"],
    ['{"sentiment": "Negative"}', "negative"],
    ['{"label": "neutral"}', "neutral"],
    ['{"value": "positive"}', "positive"],
    ["The sentiment is negative for the company.", "negative"],
    ["Answer: neutral", "neutral"],
  ])("extracts from %j", (raw, expected) => {
    expect(extractSentimentLabel(raw)).toBe(expected);
  });

  it.each([null, undefined, "", "mixed", '{"sentiment": "bullish"}', "nonpositive outlook"])(
    "returns null for %j",
    (raw) => {
      expect(extractSentimentLabel(raw)).toBeNull();
    }
  );
});

describe("toSentimentLabel", () => {
  it("narrows only exact labels", () => {
    expect(toSentimentLabel("positive")).toBe("positive");
    expect(toSentimentLabel("Positive")).toBeNull();
    expect(toSentimentLabel(1)).toBeNull();
  });
});

describe("buildSentimentPrompt", () => {
  it("includes the company, title and description", () => {
    const prompt = buildSentimentPrompt("Apple", "Apple beats", "Record iPhone sales");
    expect(prompt).toContain("company Apple");
    expect(prompt).toContain("Title: Apple beats");
    expect(prompt).toContain("Description: Record iPhone sales");
  });
});

describe("stripHtml", () => {
  it("removes tags and entities and collapses whitespace", () => {
    expect(stripHtml("<p>Apple&nbsp;<b>beats</b>\n\n estimates</p>")).toBe("Apple beats estimates");
  });
});

describe("isTickerLike", () => {
  it.each(["AAPL", "f", "brk.b", "BRK-B", "GOOGL"])("accepts %s", (q) => {
    expect(isTickerLike(q)).toBe(true);
  });

  it.each(["apple inc", "TOOLONG", "^GSPC", "BRK.BB", "123", ""])("rejects %j", (q) => {
    expect(isTickerLike(q)).toBe(false);
  });
});
