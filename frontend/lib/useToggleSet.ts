"use client";

import { useCallback, useState } from "react";

/** The set of expanded rows of a table, and a function that opens or closes one. */
export function useToggleSet<T>(): [Set<T>, (item: T) => void] {
  const [open, setOpen] = useState<Set<T>>(new Set());
  const toggle = useCallback((item: T) => {
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(item)) next.delete(item);
      else next.add(item);
      return next;
    });
  }, []);
  return [open, toggle];
}
