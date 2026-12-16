"use client";

import { useCallback, useEffect, useState } from "react";

import { apiGet } from "./api";

export interface ApiState<T> {
  data: T | null;
  error: Error | null;
  loading: boolean;
  reload: () => void;
}

interface Result<T> {
  key: string | null;
  data: T | null;
  error: Error | null;
}

/**
 * Fetch ``path`` on mount and whenever it changes; ``null`` skips the request.
 * ``loading`` is derived (the last result belongs to an older request), and the previous
 * data stays visible while a new request is in flight, so stepping the demo time does not
 * flash empty screens.
 */
export function useApi<T>(path: string | null): ApiState<T> {
  const [nonce, setNonce] = useState(0);
  const [result, setResult] = useState<Result<T>>({ key: null, data: null, error: null });
  const key = path === null ? null : `${nonce}|${path}`;

  useEffect(() => {
    if (key === null || path === null) return;
    const controller = new AbortController();
    apiGet<T>(path, controller.signal)
      .then((data) => setResult({ key, data, error: null }))
      .catch((e: unknown) => {
        if (controller.signal.aborted) return;
        const error = e instanceof Error ? e : new Error(String(e));
        setResult((prev) => ({ key, data: prev.data, error }));
      });
    return () => controller.abort();
  }, [key, path]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  const current = result.key === key;
  return {
    data: result.data,
    error: current ? result.error : null,
    loading: key !== null && !current,
    reload,
  };
}
