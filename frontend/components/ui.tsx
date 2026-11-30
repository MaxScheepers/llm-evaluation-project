/** Small building blocks shared by pages and components. */

export const SELECT =
  "rounded-md border border-gray-700 bg-gray-900 px-2 py-1 text-xs text-gray-200 focus:outline-none focus:border-indigo-500";

/** Preformatted text block for prompts, answers and judge output. */
export const TEXT_BLOCK =
  "whitespace-pre-wrap break-words rounded-md bg-gray-950 border border-gray-800 p-3 text-xs text-gray-300";

export function Block({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <p className="text-xs uppercase tracking-wider text-gray-500 mb-1">{label}</p>
      {children}
    </div>
  );
}

/** A failed request. The retry reloads the page, so every list on it is fetched again. */
export function LoadError({ message }: { message: string }) {
  return (
    <div role="alert" className="rounded-lg border border-red-800 bg-red-950/40 px-4 py-3 text-sm text-red-300">
      <p>{message}</p>
      <button
        type="button"
        onClick={() => window.location.reload()}
        className="mt-2 rounded-md border border-red-700 px-3 py-1 text-xs text-red-300 hover:bg-red-900/30"
      >
        Retry
      </button>
    </div>
  );
}
