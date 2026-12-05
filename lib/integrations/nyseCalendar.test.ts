import { describe, expect, it } from "vitest";
import { isNyseTradingDay } from "./nyseCalendar";

describe("isNyseTradingDay", () => {
  it.each([
    ["2026-01-01", "New Year's Day"],
    ["2026-01-19", "MLK Day (3rd Monday of January)"],
    ["2026-02-16", "Washington's Birthday (3rd Monday of February)"],
    ["2026-04-03", "Good Friday"],
    ["2026-05-25", "Memorial Day (last Monday of May)"],
    ["2026-06-19", "Juneteenth"],
    ["2026-07-03", "Independence Day, observed Friday (July 4 is a Saturday)"],
    ["2026-09-07", "Labor Day (1st Monday of September)"],
    ["2026-11-26", "Thanksgiving (4th Thursday of November)"],
    ["2026-12-25", "Christmas"],
  ])("treats %s as closed: %s", (date) => {
    expect(isNyseTradingDay(date)).toBe(false);
  });

  it.each(["2024-03-29", "2025-04-18", "2027-03-26"])(
    "computes Good Friday correctly (%s)",
    (date) => {
      expect(isNyseTradingDay(date)).toBe(false);
    }
  );

  it("moves a Sunday holiday to Monday", () => {
    // Juneteenth 2022 fell on a Sunday.
    expect(isNyseTradingDay("2022-06-20")).toBe(false);
    expect(isNyseTradingDay("2022-06-17")).toBe(true);
  });

  it("moves a Saturday Christmas to Friday", () => {
    expect(isNyseTradingDay("2027-12-24")).toBe(false);
  });

  it("stays open on Dec 31 when New Year's Day falls on a Saturday", () => {
    // NYSE doesn't observe a Saturday Jan 1 on the prior Friday (it would cross the year end).
    expect(isNyseTradingDay("2027-12-31")).toBe(true);
  });

  it("is closed on weekends", () => {
    expect(isNyseTradingDay("2026-12-05")).toBe(false); // Saturday
    expect(isNyseTradingDay("2026-12-06")).toBe(false); // Sunday
  });

  it("is open on ordinary weekdays, including days next to holidays", () => {
    for (const date of ["2026-12-04", "2026-07-02", "2026-11-27", "2026-04-02", "2026-04-06"]) {
      expect(isNyseTradingDay(date)).toBe(true);
    }
  });

  it("accepts a Date, read as UTC", () => {
    expect(isNyseTradingDay(new Date("2026-12-25T00:00:00Z"))).toBe(false);
    expect(isNyseTradingDay(new Date("2026-12-24T23:59:59Z"))).toBe(true);
  });

  it("has 251 trading days in 2026", () => {
    let count = 0;
    for (let d = new Date("2026-01-01T00:00:00Z"); d.getUTCFullYear() === 2026; d.setUTCDate(d.getUTCDate() + 1)) {
      if (isNyseTradingDay(d)) count++;
    }
    // 261 weekdays minus 10 weekday holidays.
    expect(count).toBe(251);
  });
});
