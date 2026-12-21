"use client";

import Link from "next/link";
import type { ReactElement } from "react";
import { Ar } from "@/components/arabic";
import { useLanguage } from "@/components/language-provider";
import { countsSentence } from "@/lib/format";
import type { TraditionSummary } from "@/lib/view";

function BundleRow({ b }: { b: TraditionSummary }): ReactElement {
  const { lang } = useLanguage();
  const showArTitle = lang === "ar" ? Boolean(b.titleAr) : !b.titleEn && Boolean(b.titleAr);
  const showClEn = lang === "en" ? Boolean(b.suggestedClEn) : !b.suggestedClAr && Boolean(b.suggestedClEn);
  const hasCl = Boolean(b.suggestedClEn || b.suggestedClAr);

  return (
    <li>
      <Link href={`/t/${b.id}`} className="group grid gap-1.5 py-5 sm:grid-cols-[minmax(0,1fr)_auto] sm:gap-6">
        <span>
          {showArTitle ? (
            <Ar as="span" className="block text-[22px] font-bold leading-relaxed group-hover:text-lapis">
              {b.titleAr}
            </Ar>
          ) : (
            <span className="block text-[21px] font-bold leading-snug group-hover:text-lapis">
              {b.titleEn || b.titleAr || b.id}
            </span>
          )}
          <span className="mt-1 block text-[15.5px] text-ink-muted">
            {countsSentence(b)}
            {b.matns > 0 ? ` · ${b.matns} distinct matns` : ""}
          </span>
        </span>
        <span className="text-[15px] text-ink-muted sm:text-right">
          {hasCl ? (
            <span className="block">
              Convergence point{" "}
              {showClEn ? (
                <span className="font-medium text-ink">{b.suggestedClEn}</span>
              ) : (
                <Ar className="text-[18px] text-ink">{b.suggestedClAr}</Ar>
              )}
            </span>
          ) : null}
          <span className="block tabular-nums">Generated {b.generatedAt.slice(0, 10)}</span>
        </span>
      </Link>
    </li>
  );
}

export function HomeBundleList({ bundles }: { bundles: readonly TraditionSummary[] }): ReactElement {
  return (
    <ul className="mt-6 divide-y divide-rule border-y border-rule">
      {bundles.map((b) => (
        <BundleRow key={b.id} b={b} />
      ))}
    </ul>
  );
}
