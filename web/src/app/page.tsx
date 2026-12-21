import Link from "next/link";
import { Suspense, type ReactElement } from "react";
import { Ar } from "@/components/arabic";
import { countsSentence } from "@/lib/format";
import { getCorpusStats, listTraditionSummaries, type TraditionSummary } from "@/lib/view";

function BundleRow({ b }: { b: TraditionSummary }): ReactElement {
  return (
    <li>
      <Link href={`/t/${b.id}`} className="group grid gap-1.5 py-5 sm:grid-cols-[minmax(0,1fr)_auto] sm:gap-6">
        <span>
          {b.titleEn ? (
            <span className="block text-[21px] font-bold leading-snug group-hover:text-lapis">{b.titleEn}</span>
          ) : (
            <Ar as="span" className="block text-[22px] font-bold leading-relaxed group-hover:text-lapis">
              {b.titleAr || b.id}
            </Ar>
          )}
          <span className="mt-1 block text-[15.5px] text-ink-muted">
            {countsSentence(b)}
            {b.matns > 0 ? ` · ${b.matns} distinct matns` : ""}
          </span>
        </span>
        <span className="text-[15px] text-ink-muted sm:text-right">
          {b.suggestedClAr === null ? null : (
            <span className="block">
              Convergence point <Ar className="text-[18px] text-ink">{b.suggestedClAr}</Ar>
            </span>
          )}
          <span className="block tabular-nums">Generated {b.generatedAt.slice(0, 10)}</span>
        </span>
      </Link>
    </li>
  );
}

async function HomeContent(): Promise<ReactElement> {
  const [{ items: bundles, total }, stats] = await Promise.all([listTraditionSummaries(50), getCorpusStats()]);
  return (
    <main className="mx-auto w-full max-w-[1040px] px-4 py-8 sm:px-8">
      <h1 className="text-[32px] font-bold leading-tight">Hadith bundles</h1>
      <p className="mt-2 max-w-[68ch] text-[16.5px] text-ink-muted">
        <span className="font-medium text-ink tabular-nums">{stats.bundles.toLocaleString()}</span> bundles covering{" "}
        <span className="tabular-nums">{stats.hadiths.toLocaleString()}</span> entries and{" "}
        <span className="tabular-nums">{stats.chains.toLocaleString()}</span> chains. Search any Arabic matn, narrator,
        or group in the sidebar, or browse the largest bundles below.
      </p>
      {bundles.length === 0 ? (
        <p className="mt-8">No bundles uploaded yet. Upload bundles with icma.cli upload or export JSON packages.</p>
      ) : (
        <>
          <ul className="mt-6 divide-y divide-rule border-y border-rule">
            {bundles.map((b) => (
              <BundleRow key={b.id} b={b} />
            ))}
          </ul>
          {total > bundles.length ? (
            <p className="mt-4 text-[14.5px] text-ink-muted">
              Showing the top {bundles.length} largest bundles of {total.toLocaleString()}. Use the sidebar search or
              &ldquo;Load more&rdquo; to browse all {total.toLocaleString()}.
            </p>
          ) : null}
        </>
      )}
    </main>
  );
}

export default function Home(): ReactElement {
  return (
    <Suspense fallback={<main className="mx-auto w-full max-w-[1040px] px-4 py-8 text-ink-muted sm:px-8">Loading bundles…</main>}>
      <HomeContent />
    </Suspense>
  );
}
