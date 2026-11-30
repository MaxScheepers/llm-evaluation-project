"use client";

import { useRouter } from "next/navigation";
import { api, View, viewQuery } from "@/lib/api";
import { useFetch } from "@/lib/useFetch";
import { SELECT } from "@/components/ui";

/** Switches the model page to another model and keeps the view. */
export default function ModelSelect({ modelId, view }: { modelId: string; view: View }) {
  const router = useRouter();
  const { data, loading } = useFetch("models", api.models);
  const models = data ?? [];
  const listed = models.some((m) => m.id === modelId);

  return (
    <select
      aria-label="Model"
      className={`${SELECT} max-w-full text-sm py-1.5`}
      value={modelId}
      onChange={(e) => router.push(`/models/${encodeURIComponent(e.target.value)}?${viewQuery(view)}`)}
    >
      {/* The current model stays visible while the list loads, and when the URL names an unknown one. */}
      {!listed && (
        <option value={modelId}>
          {modelId}
          {data !== null && !loading && " (unknown)"}
        </option>
      )}
      {models.map((m) => (
        <option key={m.id} value={m.id}>
          {m.id}
        </option>
      ))}
    </select>
  );
}
