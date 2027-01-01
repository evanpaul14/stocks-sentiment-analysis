import Link from "next/link";
import { buttonVariants } from "@/components/ui/button";

export default function NotFound() {
  return (
    <main className="flex min-h-[calc(100vh-4rem)] flex-col justify-center gap-5 px-4 sm:px-6 lg:px-10">
      <h1 className="page-title">Page not found</h1>
      <p className="max-w-md text-muted-foreground">
        The page you&apos;re looking for doesn&apos;t exist, or the stock you searched for
        couldn&apos;t be found.
      </p>
      <Link href="/" className={buttonVariants({ variant: "default", className: "w-fit" })}>
        Back to home
      </Link>
    </main>
  );
}
