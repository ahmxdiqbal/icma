"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState, type ReactElement } from "react";
import { Ar } from "@/components/arabic";
import { useLanguage } from "@/components/language-provider";
import type { TraditionSummary } from "@/lib/view";

interface BundleSidebarProps {
  initialBundles: readonly TraditionSummary[];
  totalCount: number;
}

const PAGE_SIZE = 50;

export function BundleSidebar({ initialBundles, totalCount }: BundleSidebarProps): ReactElement {
  const pathname = usePathname();
  const { lang } = useLanguage();
  const [query, setQuery] = useState("");
  const [extraItems, setExtraItems] = useState<readonly TraditionSummary[]>([]);
  const [searchResult, setSearchResult] = useState<{
    q: string;
    items: readonly TraditionSummary[];
    total: number;
  } | null>(null);
  const [loading, setLoading] = useState(false);

  const trimmed = query.trim();

  useEffect(() => {
    if (trimmed === "") return;
    let cancelled = false;
    const timer = setTimeout(() => {
      setLoading(true);
      fetch(`/api/bundles?q=${encodeURIComponent(trimmed)}&limit=${PAGE_SIZE}&offset=0`)
        .then((res) => (res.ok ? res.json() : null))
        .then((data: { items: TraditionSummary[]; total: number } | null) => {
          if (cancelled || data === null) return;
          setSearchResult({ q: trimmed, items: data.items, total: data.total });
        })
        .catch(() => {})
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 200);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [trimmed]);

  const activeSearch = trimmed !== "" && searchResult?.q === trimmed ? searchResult : null;
  const items = trimmed === "" ? [...initialBundles, ...extraItems] : (activeSearch?.items ?? []);
  const total = trimmed === "" ? totalCount : (activeSearch?.total ?? 0);
  const isSearching = trimmed !== "" && activeSearch === null;

  const loadMore = (): void => {
    if (loading || items.length >= total) return;
    setLoading(true);
    fetch(`/api/bundles?q=${encodeURIComponent(trimmed)}&limit=${PAGE_SIZE}&offset=${items.length}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { items: TraditionSummary[]; total: number } | null) => {
        if (data === null) return;
        if (trimmed === "") {
          setExtraItems((prev) => {
            const seen = new Set([...initialBundles, ...prev].map((b) => b.id));
            return [...prev, ...data.items.filter((b) => !seen.has(b.id))];
          });
        } else {
          setSearchResult((prev) => {
            if (prev === null || prev.q !== trimmed) return prev;
            const seen = new Set(prev.items.map((b) => b.id));
            return {
              q: trimmed,
              items: [...prev.items, ...data.items.filter((b) => !seen.has(b.id))],
              total: data.total,
            };
          });
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  };

  return (
    <aside
      aria-label="Bundles"
      className="flex w-full shrink-0 flex-col border-b border-rule bg-paper lg:sticky lg:top-0 lg:h-[calc(100dvh-53px)] lg:w-72 lg:border-e lg:border-b-0"
    >
      <div className="border-b border-rule px-4 py-3">
        <div className="flex items-baseline justify-between">
          <h2 className="text-[14px] font-bold uppercase tracking-wider text-ink-muted">Bundles</h2>
          <span className="text-[13px] tabular-nums text-ink-faint">
            {isSearching ? "…" : total.toLocaleString()}
          </span>
        </div>
        <input
          type="search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search Arabic, English, narrator…"
          aria-label="Search bundles"
          className="mt-2 w-full rounded border border-rule bg-transparent px-2.5 py-1 text-[14px] text-ink placeholder:text-ink-faint focus:border-lapis focus:outline-none"
        />
      </div>
      <nav className="max-h-60 overflow-y-auto lg:max-h-none lg:flex-1">
        {items.length === 0 ? (
          <p className="px-4 py-4 text-[14px] text-ink-faint">
            {loading || isSearching ? "Searching…" : "No matching bundles."}
          </p>
        ) : (
          <>
            <ul className="divide-y divide-rule/60">
              {items.map((bundle) => {
                const href = `/t/${bundle.id}`;
                const active = pathname === href;
                return (
                  <li key={bundle.id}>
                    <Link
                      href={href}
                      aria-current={active ? "page" : undefined}
                      className={`block px-4 py-3 transition-colors ${
                        active ? "border-s-2 border-lapis bg-lapis/5" : "hover:bg-ink/[0.03]"
                      }`}
                    >
                      {lang === "ar" ? (
                        bundle.titleAr ? (
                          <Ar
                            as="span"
                            className={`line-clamp-2 block text-[16px] leading-relaxed ${active ? "font-bold text-lapis" : "font-medium text-ink"}`}
                          >
                            {bundle.titleAr}
                          </Ar>
                        ) : (
                          <span
                            className={`line-clamp-2 block text-[15px] leading-snug ${active ? "font-bold text-lapis" : "font-medium text-ink"}`}
                          >
                            {bundle.titleEn || bundle.id}
                          </span>
                        )
                      ) : bundle.titleEn ? (
                        <span
                          className={`line-clamp-2 block text-[15px] leading-snug ${active ? "font-bold text-lapis" : "font-medium text-ink"}`}
                        >
                          {bundle.titleEn}
                        </span>
                      ) : (
                        <Ar
                          as="span"
                          className={`line-clamp-2 block text-[16px] leading-relaxed ${active ? "font-bold text-lapis" : "font-medium text-ink"}`}
                        >
                          {bundle.titleAr || bundle.id}
                        </Ar>
                      )}
                      <span className="mt-1 block text-[13px] tabular-nums text-ink-muted">
                        {bundle.chains} chains · {bundle.matns > 0 ? `${bundle.matns} matns` : `${bundle.texts} entries`}
                      </span>
                    </Link>
                  </li>
                );
              })}
            </ul>
            {items.length < total ? (
              <div className="border-t border-rule/60 p-3">
                <button
                  type="button"
                  onClick={loadMore}
                  disabled={loading}
                  className="w-full rounded border border-rule px-3 py-1.5 text-[13px] font-medium text-ink-muted hover:border-ink-faint hover:text-ink disabled:opacity-50"
                >
                  {loading ? "Loading…" : `Load more (${(total - items.length).toLocaleString()} left)`}
                </button>
              </div>
            ) : null}
          </>
        )}
      </nav>
    </aside>
  );
}
