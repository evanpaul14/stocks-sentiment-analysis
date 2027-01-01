"use client";

import { useEffect, useRef, useState, type CSSProperties } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { X } from "lucide-react";
import { ACCOUNT_ITEM, MAIN_ITEMS, SIGNED_OUT_ITEMS } from "@/components/layout/navItems";
import { CandleColumns } from "@/components/motion/CandleColumns";

const CLOSE_MS = 420;

type Phase = "closed" | "open" | "closing";

export function FloorMenu({ loggedIn }: { loggedIn: boolean }) {
  const pathname = usePathname();
  const items = [...MAIN_ITEMS, ...(loggedIn ? [ACCOUNT_ITEM] : SIGNED_OUT_ITEMS)];
  const currentIndex = Math.max(
    0,
    items.findIndex((item) => item.href !== "/" && pathname.startsWith(item.href)),
  );

  const [phase, setPhase] = useState<Phase>("closed");
  const [selected, setSelected] = useState(currentIndex);
  const [pendingHref, setPendingHref] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const linkRefs = useRef<Array<HTMLAnchorElement | null>>([]);

  // Close once the new page has arrived.
  const [lastPathname, setLastPathname] = useState(pathname);
  if (pathname !== lastPathname) {
    setLastPathname(pathname);
    setPhase("closed");
    setPendingHref(null);
  }

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (phase === "open" && !dialog.open) {
      dialog.showModal();
      linkRefs.current[selected]?.focus();
    } else if (phase === "closed" && dialog.open) {
      dialog.close();
    }
    if (phase !== "closing") return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const timer = setTimeout(() => setPhase("closed"), reduced ? 0 : CLOSE_MS);
    return () => clearTimeout(timer);
  }, [phase, selected]);

  function open() {
    setSelected(currentIndex);
    setPendingHref(null);
    setPhase("open");
  }

  function handleKeyDown(event: React.KeyboardEvent) {
    const last = items.length - 1;
    const next = {
      ArrowDown: selected === last ? 0 : selected + 1,
      ArrowUp: selected === 0 ? last : selected - 1,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    linkRefs.current[next]?.focus();
  }

  const active = items[selected];

  return (
    <>
      <button
        type="button"
        aria-haspopup="dialog"
        aria-expanded={phase === "open"}
        onClick={open}
        className="menu-trigger h-9 w-18 sm:w-22 xl:hidden bg-foreground font-serif text-base font-extrabold text-background pointer-coarse:h-11"
      >
        Menu
      </button>

      <dialog
        ref={dialogRef}
        aria-label="Menu"
        data-motion={phase === "closing" ? "drop" : "rise"}
        className="floor-menu"
        onCancel={(event) => {
          event.preventDefault();
          setPhase("closing");
        }}
        onClose={() => setPhase("closed")}
      >
        <CandleColumns />

        <div className="floor-menu-body">
          <nav aria-label="Main" onKeyDown={handleKeyDown}>
            <ul>
              {items.map((item, index) => (
                <li key={item.href} style={{ "--i": index } as CSSProperties}>
                  <Link
                    ref={(node) => {
                      linkRefs.current[index] = node;
                    }}
                    href={item.href}
                    aria-current={pathname === item.href ? "page" : undefined}
                    data-selected={index === selected}
                    data-pending={pendingHref === item.href}
                    className="floor-link"
                    onFocus={() => setSelected(index)}
                    onPointerMove={() => {
                      if (index !== selected) linkRefs.current[index]?.focus();
                    }}
                    onClick={(event) => {
                      // New-tab clicks leave this page, and the menu, alone.
                      if (event.metaKey || event.ctrlKey || event.shiftKey) return;
                      if (pathname === item.href) {
                        event.preventDefault();
                        setPhase("closing");
                      } else {
                        setPendingHref(item.href);
                      }
                    }}
                  >
                    <span>{item.label}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </nav>

          <div className="floor-slip" aria-hidden="true">
            <div className="floor-slip-chart">
              {active.shape.map((height, index) => (
                <span
                  key={index}
                  data-up={index === 0 || height >= active.shape[index - 1]}
                  style={{ "--h": height, "--i": index } as CSSProperties}
                />
              ))}
            </div>
            <p key={active.href}>{active.description}</p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setPhase("closing")}
          className="floor-close"
        >
          <X className="size-5" aria-hidden="true" />
          Close
        </button>
      </dialog>
    </>
  );
}
