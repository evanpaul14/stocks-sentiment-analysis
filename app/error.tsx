"use client";

import { useEffect } from "react";
import { buttonVariants } from "@/components/ui/button";

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error(error);
  }, [error]);

  return (
    <main className="flex min-h-[calc(100vh-4rem)] flex-col justify-center gap-5 px-4 sm:px-6 lg:px-10">
      <h1 className="page-title">Something went wrong</h1>
      <p className="max-w-md text-muted-foreground">
        This page hit an unexpected error. You can try again, or head back home.
      </p>
      <button type="button" onClick={reset} className={buttonVariants({ variant: "default", className: "w-fit" })}>
        Try again
      </button>
    </main>
  );
}
