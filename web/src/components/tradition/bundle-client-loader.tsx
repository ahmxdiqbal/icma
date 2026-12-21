"use client";

import { useEffect, useState, type ReactElement } from "react";
import { buildBundleGraph } from "@/lib/bundle-graph";
import type { TraditionPackage } from "@/lib/schema";
import { buildIndex } from "@/lib/tradition-index";
import type { TraditionView } from "@/lib/view";
import { TraditionExplorer } from "./tradition-explorer";

/**
 * Streams large (>250-entry) bundles over `/api/bundles/[id]` as zero-copy gzipped JSON
 * so mega-bundles (up to 1,542 entries / 2,159 chains) bypass RSC double-serialization
 * and stay well under Vercel's 4.5 MB function payload limit.
 */
export function BundleClientLoader({ id }: { id: string }): ReactElement {
  const [state, setState] = useState<{ id: string; view: TraditionView | null; error: string | null }>({
    id,
    view: null,
    error: null,
  });

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/bundles/${encodeURIComponent(id)}`)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<TraditionPackage>;
      })
      .then((pkg) => {
        if (cancelled) return;
        const graph = buildBundleGraph(pkg, buildIndex(pkg));
        setState({ id, view: { pkg, graph }, error: null });
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setState({ id, view: null, error: err instanceof Error ? err.message : "Failed to load bundle" });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [id]);

  if (state.id === id && state.error !== null) {
    return <p className="py-8 text-ink-muted">Could not load bundle ({state.error}).</p>;
  }
  if (state.id !== id || state.view === null) {
    return <p className="py-8 text-ink-muted">Streaming large bundle…</p>;
  }
  return <TraditionExplorer view={state.view} />;
}
