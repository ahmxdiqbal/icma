import { Suspense, type ReactElement } from "react";
import { HomeBundleList } from "@/components/home-bundle-list";
import { getCorpusStats, listTraditionSummaries } from "@/lib/view";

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
          <HomeBundleList bundles={bundles} />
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
