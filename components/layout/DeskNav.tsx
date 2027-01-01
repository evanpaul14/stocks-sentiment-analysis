import Link from "next/link";
import { MAIN_ITEMS, type MenuItem } from "@/components/layout/navItems";

/**
 * The menu's look laid out along the header, for screens wide enough to show
 * every section.
 */
export function DeskNav({ pathname }: { pathname: string }) {
  // Home is the logo.
  return MAIN_ITEMS.slice(1).map((item) => (
    <DeskLink key={item.href} item={item} pathname={pathname} className="hidden xl:block" />
  ));
}

export function DeskLink({
  item,
  pathname,
  className = "",
}: {
  item: MenuItem;
  pathname: string;
  className?: string;
}) {
  return (
    <div className={`desk-item relative ${className}`}>
      <Link
        href={item.href}
        aria-current={pathname.startsWith(item.href) ? "page" : undefined}
        className="desk-link"
      >
        {/* The hidden copy holds the stretched width, so neighbors don't shift. */}
        <span aria-hidden="true" className="desk-link-sizer">
          {item.label}
        </span>
        <span className="desk-link-label">{item.label}</span>
      </Link>
    </div>
  );
}
