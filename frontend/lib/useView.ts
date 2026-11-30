"use client";

import { useCallback } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Scope, View, viewQuery } from "@/lib/api";

/**
 * The view (dataset, scope, run) lives in the URL, so a reload and links keep it.
 * Defaults: allrounder (no dataset), scope = last run.
 * A dataset without a run always means all runs of that dataset.
 */
export function useView(): [View, (change: Partial<View>) => void] {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  const dataset = params.get("dataset");
  const runParam = Number(params.get("run"));
  const view: View = {
    dataset,
    // Also covers old links with a dataset and scope=last, which no tab can show.
    scope: (dataset !== null || params.get("scope") === "all" ? "all" : "last") as Scope,
    // A run only makes sense together with a dataset.
    run: dataset !== null && Number.isInteger(runParam) && runParam > 0 ? runParam : null,
  };

  const setView = useCallback(
    (change: Partial<View>) => {
      const next: View = { ...view, ...change };
      // Picking a scope leaves single-run mode; switching dataset drops the old run.
      if (change.scope !== undefined && change.run === undefined) next.run = null;
      if (change.dataset !== undefined && change.run === undefined) next.run = null;
      router.replace(`${pathname}?${viewQuery(next)}`, { scroll: false });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [router, pathname, view.dataset, view.scope, view.run],
  );
  return [view, setView];
}
