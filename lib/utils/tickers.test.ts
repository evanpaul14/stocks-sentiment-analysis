import { describe, expect, it } from "vitest";
import {
  SEO_SENTIMENT_COMPANIES,
  companySlug,
  displayTicker,
  findSeoCompanyBySlug,
  findSeoCompanyByTicker,
  isIndexCompany,
  isPlausibleSymbol,
  relatedCompanies,
} from "./tickers";

const byTicker = (ticker: string) => SEO_SENTIMENT_COMPANIES.find((c) => c.ticker === ticker)!;

describe("companySlug", () => {
  it("builds the sentiment page slug", () => {
    expect(companySlug("Apple")).toBe("sentiment-of-apple-stock");
    expect(companySlug("Dow Jones Industrial Average")).toBe(
      "sentiment-of-dow-jones-industrial-average-stock"
    );
  });

  it("drops ampersands instead of splitting on them", () => {
    expect(companySlug("S&P 500")).toBe("sentiment-of-sp-500-stock");
    expect(companySlug("Johnson & Johnson")).toBe("sentiment-of-johnson-johnson-stock");
  });

  it("gives every configured company a unique slug", () => {
    const slugs = SEO_SENTIMENT_COMPANIES.map((c) => companySlug(c.companyName));
    expect(new Set(slugs).size).toBe(slugs.length);
  });
});

describe("findSeoCompanyBySlug", () => {
  it("round-trips every company through its slug", () => {
    for (const company of SEO_SENTIMENT_COMPANIES) {
      expect(findSeoCompanyBySlug(companySlug(company.companyName))).toBe(company);
    }
  });

  it("returns undefined for an unknown slug", () => {
    expect(findSeoCompanyBySlug("sentiment-of-nobody-stock")).toBeUndefined();
  });
});

describe("findSeoCompanyByTicker", () => {
  it("matches the lookup symbol case-insensitively", () => {
    expect(findSeoCompanyByTicker("aapl")?.companyName).toBe("Apple");
    expect(findSeoCompanyByTicker("^gspc")?.companyName).toBe("S&P 500");
  });

  it("matches the display ticker", () => {
    expect(findSeoCompanyByTicker("SPX")?.ticker).toBe("^GSPC");
    expect(findSeoCompanyByTicker("dji")?.ticker).toBe("^DJI");
  });

  it("returns undefined for a ticker that isn't configured", () => {
    expect(findSeoCompanyByTicker("ZZZZ")).toBeUndefined();
  });
});

describe("displayTicker / isIndexCompany", () => {
  it("prefers an explicit displayTicker, else strips a leading caret", () => {
    expect(displayTicker(byTicker("^GSPC"))).toBe("SPX");
    expect(displayTicker(byTicker("^IXIC"))).toBe("IXIC");
    expect(displayTicker(byTicker("AAPL"))).toBe("AAPL");
  });

  it("flags only the index group", () => {
    expect(isIndexCompany(byTicker("^DJI"))).toBe(true);
    expect(isIndexCompany(byTicker("AAPL"))).toBe(false);
  });
});

describe("relatedCompanies", () => {
  it("returns peers from the same group, excluding the company itself", () => {
    const related = relatedCompanies(byTicker("AAPL")).map((c) => c.ticker);
    expect(related).toEqual(["MSFT", "NVDA", "TSLA", "ANT"]);
  });

  it("respects the limit", () => {
    expect(relatedCompanies(byTicker("JPM"), 2).map((c) => c.ticker)).toEqual(["BAC", "V"]);
  });

  it("never links across clusters", () => {
    for (const company of SEO_SENTIMENT_COMPANIES) {
      for (const peer of relatedCompanies(company, 100)) {
        expect(peer.groups.some((g) => company.groups.includes(g))).toBe(true);
      }
    }
  });
});

describe("isPlausibleSymbol", () => {
  it.each(["AAPL", "BRK-B", "BRK.B", "^GSPC", "EURUSD=X", "V", "0700.HK"])("accepts %s", (s) => {
    expect(isPlausibleSymbol(s)).toBe(true);
  });

  it.each(["", "aapl", "-AB", ".AB", "A B", "AAPL;DROP", "A".repeat(16), "../etc"])(
    "rejects %j",
    (s) => {
      expect(isPlausibleSymbol(s)).toBe(false);
    }
  );

  it("allows up to 15 characters", () => {
    expect(isPlausibleSymbol("A".repeat(15))).toBe(true);
  });
});
