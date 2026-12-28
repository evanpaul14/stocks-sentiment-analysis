"use client";

import { useEffect, useRef, useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Search, User, X } from "lucide-react";
import { FloorMenu } from "@/components/layout/FloorMenu";
import { SearchBar } from "@/components/search/SearchBar";
import { buttonVariants } from "@/components/ui/button";
import { useSession } from "@/lib/auth/useSession";

const NAV_LINKS = [
  { href: "/watchlist", label: "Watchlist" },
  { href: "/trending", label: "Trending" },
  { href: "/market-summary", label: "Market summary" },
  { href: "/blog", label: "Blog" },
];

export function Header() {
  const [isScrolled, setIsScrolled] = useState(false);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const pathname = usePathname();
  const { loggedIn } = useSession();
  const mobileSearchRef = useRef<HTMLDivElement>(null);
  const searchOpenButtonRef = useRef<HTMLButtonElement>(null);

  // Adjust state during render rather than resetting it in an effect —
  // avoids an extra render pass on navigation (see React docs: "Adjusting
  // state when a prop changes").
  const [lastPathname, setLastPathname] = useState(pathname);
  if (pathname !== lastPathname) {
    setLastPathname(pathname);
    setIsSearchOpen(false);
  }

  useEffect(() => {
    // Hysteresis: shrinking the header changes its height, which shifts
    // scrollY across a single fixed threshold and toggles it right back
    // (visible as bouncing). Separate enter/exit points give it a dead
    // zone wider than that shift so it can't retrigger itself.
    function handleScroll() {
      setIsScrolled((wasScrolled) =>
        wasScrolled ? window.scrollY > 4 : window.scrollY > 24,
      );
    }
    handleScroll();
    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  useEffect(() => {
    if (!isSearchOpen) return;
    function handleEscape(event: KeyboardEvent) {
      if (event.key !== "Escape") return;
      setIsSearchOpen(false);
      searchOpenButtonRef.current?.focus();
    }
    document.addEventListener("keydown", handleEscape);
    return () => document.removeEventListener("keydown", handleEscape);
  }, [isSearchOpen]);

  // Lets other components (e.g. the empty watchlist) ask the header to open
  // search: focus the desktop input if it's visible, else open the mobile bar.
  useEffect(() => {
    function handleOpenSearch() {
      const desktopInput = Array.from(
        document.querySelectorAll<HTMLInputElement>("header input")
      ).find((el) => el.offsetParent !== null);
      if (desktopInput) desktopInput.focus();
      else setIsSearchOpen(true);
    }
    window.addEventListener("open-search", handleOpenSearch);
    return () => window.removeEventListener("open-search", handleOpenSearch);
  }, []);

  useEffect(() => {
    if (isSearchOpen) {
      mobileSearchRef.current?.querySelector("input")?.focus();
    }
  }, [isSearchOpen]);

  return (
    <header
      className={`sticky top-0 z-40 border-b border-border bg-background transition-[padding] duration-200 ${
        isScrolled ? "py-2" : "py-4"
      }`}
    >
      <div className="mx-auto flex max-w-4xl items-center justify-between gap-3 px-4 sm:gap-4 sm:max-w-none sm:px-6 lg:px-10">
        <Link
          href="/"
          className="flex shrink-0 items-center gap-2 whitespace-nowrap font-serif text-lg font-extrabold text-foreground [font-stretch:75%]"
        >
          <Image
            src="/logo-mark.png"
            alt=""
            width={28}
            height={28}
            priority
            className="size-7"
          />
          Stock Sentiment
        </Link>

        <div className="hidden min-w-0 flex-1 lg:block">
          <SearchBar showSuggestions className="" />
        </div>

        <div className="flex shrink-0 items-center gap-4 lg:gap-6">
          <nav aria-label="Main" className="hidden items-center gap-4 whitespace-nowrap text-sm sm:flex lg:gap-6">
            {NAV_LINKS.map((link) => (
              <Link
                key={link.href}
                href={link.href}
                aria-current={pathname === link.href ? "page" : undefined}
                className={`hidden transition-colors xl:block ${
                  pathname === link.href
                    ? "text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                {link.label}
              </Link>
            ))}
            {loggedIn ? (
              <Link
                href="/account"
                aria-label="Account"
                aria-current={pathname === "/account" ? "page" : undefined}
                className="text-muted-foreground transition-colors hover:text-foreground [&_svg]:transition-transform [&_svg]:duration-150 [&_svg]:hover:scale-110"
              >
                <User className="size-5" />
              </Link>
            ) : (
              <>
                <Link
                  href="/login"
                  className="text-muted-foreground transition-colors hover:text-foreground"
                >
                  Sign in
                </Link>
                <Link href="/signup" className={buttonVariants({ variant: "default", size: "sm" })}>
                  Sign up
                </Link>
              </>
            )}
          </nav>

          <button
            ref={searchOpenButtonRef}
            type="button"
            aria-label={isSearchOpen ? "Close search" : "Open search"}
            aria-expanded={isSearchOpen}
            className="-m-3 p-3 text-muted-foreground transition-colors hover:text-foreground lg:hidden"
            onClick={() => setIsSearchOpen((open) => !open)}
          >
            {isSearchOpen ? <X className="size-5" /> : <Search className="size-5" />}
          </button>
          <FloorMenu loggedIn={loggedIn} />
        </div>
      </div>

      {isSearchOpen && (
        <div
          ref={mobileSearchRef}
          className="animate-fade-in-down mx-auto mt-3 flex max-w-4xl justify-center px-4 lg:hidden"
        >
          <SearchBar showSuggestions />
        </div>
      )}
    </header>
  );
}
