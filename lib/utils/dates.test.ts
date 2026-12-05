import { describe, expect, it } from "vitest";
import {
  currentEasternTime,
  formatDateLabel,
  formatDateLabelWithWeekday,
  formatLongDate,
  formatWeekOfLabel,
  todayInEastern,
  toIsoDateTime,
} from "./dates";

describe("toIsoDateTime", () => {
  it("turns a SQLite CURRENT_TIMESTAMP into a UTC ISO string", () => {
    expect(toIsoDateTime("2026-09-09 20:15:05")).toBe("2026-09-09T20:15:05Z");
    expect(new Date(toIsoDateTime("2026-09-09 20:15:05")).toISOString()).toBe(
      "2026-09-09T20:15:05.000Z"
    );
  });

  it("passes ISO strings through unchanged", () => {
    expect(toIsoDateTime("2026-09-09T20:15:05.000Z")).toBe("2026-09-09T20:15:05.000Z");
    expect(toIsoDateTime("2026-09-09T20:15:05-04:00")).toBe("2026-09-09T20:15:05-04:00");
  });
});

describe("formatLongDate", () => {
  it("formats a Date as a long US date", () => {
    expect(formatLongDate(new Date(2026, 8, 9, 12))).toBe("September 9, 2026");
  });
});

describe("todayInEastern", () => {
  it("returns the Eastern civil date, not the UTC one, late in the evening", () => {
    // 03:00 UTC on Mar 10 is 23:00 EDT on Mar 9 (DST began Mar 8, 2026).
    expect(todayInEastern(new Date("2026-03-10T03:00:00Z"))).toBe("2026-03-09");
  });

  it("uses EST (UTC-5) in winter", () => {
    // 04:30 UTC on Jan 15 is 23:30 EST on Jan 14.
    expect(todayInEastern(new Date("2026-01-15T04:30:00Z"))).toBe("2026-01-14");
    expect(todayInEastern(new Date("2026-01-15T05:30:00Z"))).toBe("2026-01-15");
  });
});

describe("currentEasternTime", () => {
  it("returns the Eastern hour and minute", () => {
    expect(currentEasternTime(new Date("2026-07-01T20:45:00Z"))).toEqual({ hour: 16, minute: 45 });
  });

  it("reports midnight as hour 0, not 24", () => {
    expect(currentEasternTime(new Date("2026-07-01T04:05:00Z"))).toEqual({ hour: 0, minute: 5 });
  });
});

describe("formatDateLabel / formatDateLabelWithWeekday", () => {
  it("formats a date key without shifting it by the local timezone", () => {
    expect(formatDateLabel("2026-08-21")).toBe("August 21, 2026");
    expect(formatDateLabel("2026-01-01")).toBe("January 1, 2026");
  });

  it("includes the weekday", () => {
    expect(formatDateLabelWithWeekday("2026-07-17")).toBe("Friday, July 17, 2026");
  });
});

describe("formatWeekOfLabel", () => {
  it("returns the Monday of the current Eastern week", () => {
    expect(formatWeekOfLabel(new Date("2026-08-12T16:00:00Z"))).toBe("August 10, 2026"); // Wednesday
    expect(formatWeekOfLabel(new Date("2026-08-10T16:00:00Z"))).toBe("August 10, 2026"); // Monday itself
  });

  it("treats Sunday as the end of the week, not the start", () => {
    expect(formatWeekOfLabel(new Date("2026-08-16T16:00:00Z"))).toBe("August 10, 2026");
  });

  it("uses the Eastern date to pick the week", () => {
    // 02:00 UTC Monday Aug 17 is still Sunday Aug 16 in New York.
    expect(formatWeekOfLabel(new Date("2026-08-17T02:00:00Z"))).toBe("August 10, 2026");
  });

  it("crosses a month boundary", () => {
    expect(formatWeekOfLabel(new Date("2026-10-01T16:00:00Z"))).toBe("September 28, 2026");
  });
});
