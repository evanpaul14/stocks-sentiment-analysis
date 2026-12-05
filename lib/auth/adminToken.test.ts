import { describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";
import { isAuthorizedAdminRequest } from "./adminToken";

function request(authorization?: string) {
  const headers = new Headers();
  if (authorization !== undefined) headers.set("authorization", authorization);
  return new NextRequest("http://localhost/api/market-summary/generate", {
    method: "POST",
    headers,
  });
}

describe("isAuthorizedAdminRequest", () => {
  it("accepts the configured bearer token", () => {
    vi.stubEnv("ADMIN_API_TOKEN", "s3cret-token");
    expect(isAuthorizedAdminRequest(request("Bearer s3cret-token"))).toBe(true);
  });

  it("rejects everything when no token is configured", () => {
    vi.stubEnv("ADMIN_API_TOKEN", "");
    expect(isAuthorizedAdminRequest(request("Bearer "))).toBe(false);
    expect(isAuthorizedAdminRequest(request("Bearer anything"))).toBe(false);
  });

  it.each([
    ["no header", undefined],
    ["a wrong token", "Bearer s3cret-tokeX"],
    ["a token prefix", "Bearer s3cret"],
    ["a longer token", "Bearer s3cret-token-and-more"],
    ["a different scheme", "Basic s3cret-token"],
    ["lowercase bearer", "bearer s3cret-token"],
    ["an empty bearer", "Bearer "],
  ])("rejects %s", (_label, header) => {
    vi.stubEnv("ADMIN_API_TOKEN", "s3cret-token");
    expect(isAuthorizedAdminRequest(request(header))).toBe(false);
  });
});
