"use client";

import { useState, type ReactElement } from "react";
import { Ar } from "@/components/arabic";
import type { BundleEnLookup, UiLang } from "@/lib/i18n";
import { bookTitleFor } from "@/lib/labels";
import type { MatnGroup } from "@/lib/schema";
import { useExplorer } from "./explorer-context";

const PAGE_STEP = 50;

function collectorLabel(
  chainId: number,
  index: ReturnType<typeof useExplorer>["index"],
  lang: UiLang,
  enLookup: BundleEnLookup,
): { text: string; lang: "ar" | "en" } {
  const chain = index.chains.get(chainId);
  if (chain === undefined) return { text: `Chain ${chainId}`, lang: "en" };
  const hadith = index.hadiths.get(chain.hadith_id);
  const book = hadith === undefined ? undefined : index.books.get(hadith.book_id);
  return book ? bookTitleFor(book.title_ar, lang, enLookup) : { text: `Chain ${chainId}`, lang: "en" };
}

export function MatnList({ matns }: { matns: readonly MatnGroup[] }): ReactElement {
  const { actions, index, lang, enLookup } = useExplorer();
  const [visibleCount, setVisibleCount] = useState(PAGE_STEP);
  const totalChains = matns.reduce((sum, m) => sum + m.chain_ids.length, 0);
  const shown = matns.slice(0, visibleCount);

  return (
    <section aria-labelledby="matns-heading" className="mx-auto max-w-[1100px]">
      <h2 id="matns-heading" className="text-[21px] font-bold">
        {matns.length} distinct matns across {totalChains} chains
      </h2>
      <p className="mt-1 mb-4 max-w-[70ch] text-[15px] text-ink-muted">
        Extracted from each chain with the local matn tagger and grouped by identical normalized wording, most frequent
        first. Click any chain to highlight it in the bundle.
      </p>
      <div className="divide-y divide-rule border-t border-rule">
        {shown.map((matn) => (
          <article
            key={matn.id}
            style={{ contentVisibility: "auto", containIntrinsicSize: "0 140px" }}
            className="grid gap-4 py-5 md:grid-cols-[minmax(0,13rem)_minmax(0,1fr)] md:gap-8"
          >
            <header className="space-y-2">
              <div className="flex items-baseline gap-2">
                <span className="rounded bg-ink/10 px-2 py-0.5 text-[13px] font-bold tabular-nums text-ink">
                  {matn.id}
                </span>
                <span className="text-[14px] tabular-nums text-ink-muted">
                  {matn.chain_ids.length} {matn.chain_ids.length === 1 ? "chain" : "chains"}
                </span>
              </div>
              <ul className="flex flex-wrap gap-1.5">
                {matn.chain_ids.slice(0, 24).map((chainId) => {
                  const chain = index.chains.get(chainId);
                  const inBundle = chain?.in_bundle ?? false;
                  const label = collectorLabel(chainId, index, lang, enLookup);
                  return inBundle ? (
                    <li key={chainId}>
                      <button
                        type="button"
                        onClick={() => actions.selectChain(chainId, true)}
                        title={`Highlight chain ${chainId} in bundle`}
                        className="rounded border border-rule px-2 py-0.5 text-[13px] hover:border-lapis hover:text-lapis"
                      >
                        {label.lang === "ar" ? <Ar className="text-[14px]">{label.text}</Ar> : <span>{label.text}</span>}
                        <span className="ms-1.5 text-[12px] tabular-nums text-ink-faint">#{chainId}</span>
                      </button>
                    </li>
                  ) : (
                    <li key={chainId} className="px-2 py-0.5 text-[13px] text-ink-faint">
                      #{chainId}
                    </li>
                  );
                })}
                {matn.chain_ids.length > 24 ? (
                  <li className="px-2 py-0.5 text-[12.5px] tabular-nums text-ink-faint">
                    +{matn.chain_ids.length - 24} more
                  </li>
                ) : null}
              </ul>
            </header>
            <div dir="rtl" lang="ar" className="min-w-0 font-arabic text-[21px] leading-[2.1] text-ink">
              {matn.text_ar}
            </div>
          </article>
        ))}
      </div>
      {visibleCount < matns.length ? (
        <div className="mt-6 flex gap-3">
          <button
            type="button"
            onClick={() => setVisibleCount((n) => n + PAGE_STEP)}
            className="rounded border border-rule px-4 py-2 text-[14px] font-medium hover:border-ink-faint"
          >
            Show {Math.min(PAGE_STEP, matns.length - visibleCount)} more ({matns.length - visibleCount} remaining)
          </button>
          {matns.length - visibleCount > PAGE_STEP ? (
            <button
              type="button"
              onClick={() => setVisibleCount(matns.length)}
              className="rounded border border-rule px-4 py-2 text-[14px] text-ink-muted hover:border-ink-faint hover:text-ink"
            >
              Show all {matns.length}
            </button>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
