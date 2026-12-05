import { describe, expect, it } from "vitest";
import { classifyObscenity } from "./obscenity";

describe("classifyObscenity", () => {
  it("passes ordinary market talk", () => {
    expect(classifyObscenity("AAPL looks strong into earnings, adding more shares")).toBe("clean");
  });

  it("doesn't flag words that merely contain a listed term", () => {
    expect(classifyObscenity("Analysts in Scunthorpe are bullish on Essex grocers")).toBe("clean");
  });

  it("flags general profanity without blocking it", () => {
    expect(classifyObscenity("this stock is shit")).toBe("profanity");
    expect(classifyObscenity("what the fuck happened to TSLA")).toBe("profanity");
  });

  it("blocks sexual terms", () => {
    expect(classifyObscenity("buy my porn")).toBe("blocked");
  });

  it("blocks slurs even alongside other profanity", () => {
    expect(classifyObscenity("shit, what a retard")).toBe("blocked");
  });

  it.each([
    ["FUCK this", "profanity"],
    ["fuuuuck this", "profanity"],
    ["sh1t stock", "profanity"],
    ["f*ck", "profanity"],
    ["p0rn", "blocked"],
  ])("sees through case, repeats and leetspeak: %j", (text, level) => {
    expect(classifyObscenity(text)).toBe(level);
  });
});
