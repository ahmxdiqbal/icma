import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense, type ReactElement } from "react";
import { AttributionFooter } from "@/components/attribution-footer";
import { BundleClientLoader } from "@/components/tradition/bundle-client-loader";
import { TraditionExplorer } from "@/components/tradition/tradition-explorer";
import { countsSentence } from "@/lib/format";
import { listTraditionIds } from "@/lib/load";
import type { Source } from "@/lib/schema";
import { getTraditionHeader, getTraditionTitle, getTraditionView } from "@/lib/view";

type Params = PageProps<"/t/[id]">["params"];

const DEFAULT_SOURCE: Source = {
  dataset: "hadith-kg",
  url: "https://huggingface.co/datasets/emadjumaah/hadith-kg",
  license: "CC BY 4.0",
  attribution: "Emad Jumaah, Hadith Knowledge Graph (2026)",
  selection: { group_id: 0, anchor_narrator_ids: [] },
};

/** Bundles above 250 entries stream over /api/bundles/[id] as zero-copy gzipped JSON. */
const STREAM_THRESHOLD_ENTRIES = 250;

export function generateStaticParams(): Array<{ id: string }> {
  return listTraditionIds().map((id) => ({ id }));
}

export async function generateMetadata({ params }: PageProps<"/t/[id]">): Promise<Metadata> {
  const { id } = await params;
  const meta = await getTraditionTitle(id);
  const title = meta?.titleEn || meta?.titleAr || "Bundle not found";
  return { title };
}

function Breadcrumb(): ReactElement {
  return (
    <nav aria-label="Breadcrumb" className="text-[14px] lg:hidden">
      <Link href="/" className="text-ink-muted hover:text-lapis">
        All bundles
      </Link>
    </nav>
  );
}

function LoadingTradition(): ReactElement {
  return (
    <main className="mx-auto w-full max-w-[1440px] px-4 py-6 sm:px-6">
      <Breadcrumb />
      <p className="mt-4 text-ink-muted">Loading the bundle&hellip;</p>
    </main>
  );
}

async function TraditionContent({ params }: { params: Params }): Promise<ReactElement> {
  const { id } = await params;
  const header = await getTraditionHeader(id);
  if (header === null) notFound();

  const isLarge = header.hadith_count > STREAM_THRESHOLD_ENTRIES;
  const view = isLarge ? null : await getTraditionView(id);
  if (!isLarge && view === null) notFound();

  const titleEn = view?.pkg.title_en ?? header.title_en;
  const titleAr = view?.pkg.title_ar ?? header.title_ar;
  const source = view?.pkg.source ?? DEFAULT_SOURCE;

  return (
    <>
      <main className="mx-auto w-full max-w-[1440px] px-4 py-6 sm:px-6">
        <Breadcrumb />
        {titleEn ? (
          <h1 className="mt-1 text-[30px] font-bold leading-tight sm:text-[36px]">{titleEn}</h1>
        ) : (
          <h1 dir="rtl" lang="ar" className="mt-1 font-arabic text-[28px] font-bold leading-relaxed sm:text-[32px]">
            {titleAr || id}
          </h1>
        )}
        <p className="mt-1 mb-5 text-[16px] text-ink-muted">
          {countsSentence({
            texts: header.hadith_count,
            books: header.book_count,
            chains: header.chain_count,
            narrators: header.narrator_count,
          })}
        </p>
        {view !== null ? <TraditionExplorer view={view} /> : <BundleClientLoader id={id} />}
      </main>
      <AttributionFooter
        sources={[source]}
        note={`Package generated ${header.generated_at.slice(0, 10)}.`}
      />
    </>
  );
}

export default function TraditionPage({ params }: PageProps<"/t/[id]">): ReactElement {
  return (
    <Suspense fallback={<LoadingTradition />}>
      <TraditionContent params={params} />
    </Suspense>
  );
}
