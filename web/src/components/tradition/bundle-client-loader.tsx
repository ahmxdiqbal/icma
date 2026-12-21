"use client";

import { useEffect, useState, type ReactElement } from "react";
import { buildBundleGraph } from "@/lib/bundle-graph";
import { sliceFromEnDict, type EnDict } from "@/lib/i18n";
import type { TraditionPackage } from "@/lib/schema";
import { buildIndex } from "@/lib/tradition-index";
import type { TraditionView } from "@/lib/view";
import { TraditionExplorer } from "./tradition-explorer";

const EMPTY_EN_DICT: EnDict = { narrators: {}, books: {}, booksByAr: {} };
let enDictPromise: Promise<EnDict> | null = null;

function fetchEnDict(): Promise<EnDict> {
  if (enDictPromise === null) {
    enDictPromise = fetch("/api/en-dict")
      .then((res) => (res.ok ? (res.json() as Promise<Partial<EnDict>>) : EMPTY_EN_DICT))
      .then((raw) => ({
        narrators: raw.narrators ?? {},
        books: raw.books ?? {},
        booksByAr: raw.booksByAr ?? {},
      }))
      .catch(() => {
        enDictPromise = null;
        return EMPTY_EN_DICT;
      });
  }
  return enDictPromise;
}

/**
 * Streams large (>250-entry) bundles over `/api/bundles/[id]` as zero-copy gzipped JSON
 * in parallel with the cached `/api/en-dict` dictionary so mega-bundles (up to 1,542 entries /
 * 2,159 chains) render full English names on frame 1 while staying under Vercel's payload limit.
 */
export function BundleClientLoader({ id }: { id: string }): ReactElement {
  const [state, setState] = useState<{ id: string; view: TraditionView | null; error: string | null }>({
    id,
    view: null,
    error: null,
  });

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      fetch(`/api/bundles/${encodeURIComponent(id)}`).then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.json() as Promise<TraditionPackage>;
      }),
      fetchEnDict(),
    ])
      .then(([pkg, fullDict]) => {
        if (cancelled) return;
        const graph = buildBundleGraph(pkg, buildIndex(pkg));
        const enLookup = sliceFromEnDict(pkg, fullDict);
        setState({ id, view: { pkg, graph, enLookup }, error: null });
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
