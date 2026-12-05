import { beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("./jev", () => ({ classifyBatchWithJev: vi.fn() }));
vi.mock("./geminiDecision", () => ({ classifyWithGeminiDecision: vi.fn() }));
vi.mock("./cloudflare", () => ({ classifyWithCloudflare: vi.fn() }));

import { classifyBatchWithJev } from "./jev";
import { classifyWithGeminiDecision } from "./geminiDecision";
import { classifyWithCloudflare } from "./cloudflare";
import { ModelOverloadedError, classifySentimentBatch } from "./classify";

const jev = vi.mocked(classifyBatchWithJev);
const gemini = vi.mocked(classifyWithGeminiDecision);
const cloudflare = vi.mocked(classifyWithCloudflare);

const articles = [
  { title: "Apple beats estimates", description: "Record quarter" },
  { title: "Apple faces lawsuit" },
];

const values = (results: PromiseSettledResult<unknown>[]) =>
  results.map((r) => (r.status === "fulfilled" ? r.value : r.reason));

beforeEach(() => {
  jev.mockReset();
  gemini.mockReset().mockResolvedValue(null);
  cloudflare.mockReset().mockResolvedValue(null);
});

describe("classifySentimentBatch", () => {
  it("uses Jev's batch answers without calling any fallback", async () => {
    jev.mockResolvedValue(["positive", "negative"]);
    expect(values(await classifySentimentBatch("Apple", articles))).toEqual(["positive", "negative"]);
    expect(jev).toHaveBeenCalledWith("Apple", [
      { title: "Apple beats estimates", description: "Record quarter" },
      { title: "Apple faces lawsuit", description: "" },
    ]);
    expect(gemini).not.toHaveBeenCalled();
    expect(cloudflare).not.toHaveBeenCalled();
  });

  it("falls back per article only where Jev gave no answer", async () => {
    jev.mockResolvedValue(["positive", null]);
    gemini.mockResolvedValue("neutral");
    expect(values(await classifySentimentBatch("Apple", articles))).toEqual(["positive", "neutral"]);
    expect(gemini).toHaveBeenCalledTimes(1);
    expect(gemini).toHaveBeenCalledWith("Apple", "Apple faces lawsuit", "");
  });

  it("falls back for every article when the Jev batch fails", async () => {
    jev.mockResolvedValue(null);
    gemini.mockResolvedValueOnce("positive").mockResolvedValueOnce(null);
    cloudflare.mockResolvedValue("negative");
    expect(values(await classifySentimentBatch("Apple", articles))).toEqual(["positive", "negative"]);
    expect(cloudflare).toHaveBeenCalledTimes(1);
  });

  it("rejects just the articles no classifier could label", async () => {
    jev.mockResolvedValue([null, "neutral"]);
    const [first, second] = await classifySentimentBatch("Apple", articles);
    expect(first.status).toBe("rejected");
    expect((first as PromiseRejectedResult).reason).toBeInstanceOf(ModelOverloadedError);
    expect(second).toEqual({ status: "fulfilled", value: "neutral" });
  });

  it("returns an empty list for no articles", async () => {
    jev.mockResolvedValue(null);
    expect(await classifySentimentBatch("Apple", [])).toEqual([]);
  });
});
