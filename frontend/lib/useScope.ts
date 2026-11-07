"use client";

import { useCallback } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Scope } from "@/lib/api";

/** Scope lives in the URL (?scope=all) so a reload and links keep it. Default: last run. */
export function useScope(): [Scope, (scope: Scope) => void] {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const scope: Scope = params.get("scope") === "all" ? "all" : "last";

  const setScope = useCallback(
    (next: Scope) => router.replace(`${pathname}?scope=${next}`, { scroll: false }),
    [router, pathname],
  );
  return [scope, setScope];
}
