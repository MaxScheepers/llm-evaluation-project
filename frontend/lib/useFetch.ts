"use client";

import { useEffect, useState } from "react";

interface State<T> {
  key: string;
  data: T | null;
  error: unknown;
  done: boolean;
}

/**
 * Loads data and reloads it when `key` changes; `key` must name everything `load` depends
 * on. An answer for an earlier key is dropped, so a slow request cannot overwrite a newer
 * one, and the data or error of an earlier key is never shown.
 */
export function useFetch<T>(key: string, load: () => Promise<T>) {
  const [state, setState] = useState<State<T>>({ key, data: null, error: null, done: false });

  useEffect(() => {
    let stale = false;
    setState({ key, data: null, error: null, done: false });
    load().then(
      (data) => {
        if (!stale) setState({ key, data, error: null, done: true });
      },
      (error: unknown) => {
        if (!stale) setState({ key, data: null, error, done: true });
      },
    );
    return () => {
      stale = true;
    };
    // load is a new function on every render; key stands for its inputs
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // Right after a key change the effect has not run yet: report loading, not the old state.
  return state.key === key && state.done
    ? { data: state.data, error: state.error, loading: false }
    : { data: null, error: null, loading: true };
}
