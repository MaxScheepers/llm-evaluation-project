"use client";

import { Suspense, useEffect } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import { api, errorText } from "@/lib/api";
import { useFetch } from "@/lib/useFetch";
import { LoadError } from "@/components/ui";

/** The "Models" tab: opens the first model; its page has the dropdown to pick another. */
function FirstModel() {
  const router = useRouter();
  // Without a view in the URL the tab starts with all runs.
  const query = useSearchParams().toString() || "scope=all";
  const { data: models, error } = useFetch("models", api.models);
  const first = models?.[0]?.id;

  useEffect(() => {
    // replace, so that "back" does not land here and jump forward again.
    if (first !== undefined) router.replace(`/models/${encodeURIComponent(first)}?${query}`);
  }, [first, query, router]);

  if (error !== null) return <LoadError message={errorText(error)} />;
  if (models?.length === 0) {
    return <p className="text-sm text-gray-400">No models yet. They appear after the first evaluation run.</p>;
  }
  return <p className="text-sm text-gray-500">Loading…</p>;
}

export default function ModelsPage() {
  return (
    <Suspense fallback={<p className="text-sm text-gray-500">Loading…</p>}>
      <FirstModel />
    </Suspense>
  );
}
