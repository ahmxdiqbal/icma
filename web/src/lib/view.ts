/** Server-side assembly of what the pages render. Cached briefly so DB uploads show up cleanly. */
import { cacheLife } from "next/cache";
import { buildBundleGraph, type BundleGraph } from "./bundle-graph";
import {
  getDbCorpusStats,
  loadBundle,
  loadBundleHeader,
  loadBundleTitle,
  queryDbBundles,
  type DbBundleHeader,
  type DbBundleRow,
  type DbCorpusStats,
} from "./bundle-store";
import { labelOfKey } from "./labels";
import { listTraditionIds, loadTradition } from "./load";
import type { TraditionPackage } from "./schema";
import { buildIndex } from "./tradition-index";

export interface TraditionView {
  pkg: TraditionPackage;
  graph: BundleGraph;
}

export interface TraditionSummary {
  id: string;
  titleEn: string;
  titleAr: string;
  generatedAt: string;
  texts: number;
  books: number;
  chains: number;
  narrators: number;
  matns: number;
  suggestedClAr: string | null;
}

export interface BundlePageResult {
  items: TraditionSummary[];
  total: number;
}

export async function getTraditionHeader(id: string): Promise<DbBundleHeader | null> {
  "use cache";
  cacheLife("hours");
  return loadBundleHeader(id);
}

export async function getTraditionTitle(id: string): Promise<{ titleEn: string; titleAr: string } | null> {
  "use cache";
  cacheLife("hours");
  return loadBundleTitle(id);
}

export async function getTraditionView(id: string): Promise<TraditionView | null> {
  "use cache";
  cacheLife("hours");
  const pkg = await loadBundle(id);
  if (pkg === null) return null;
  const graph = buildBundleGraph(pkg, buildIndex(pkg));
  return { pkg, graph };
}

function summarize(pkg: TraditionPackage): TraditionSummary {
  const index = buildIndex(pkg);
  const cl = pkg.bundle.suggested_cl;
  return {
    id: pkg.id,
    titleEn: pkg.title_en,
    titleAr: pkg.title_ar ?? "",
    generatedAt: pkg.generated_at,
    texts: pkg.hadiths.length,
    books: pkg.books.length,
    chains: pkg.chains.length,
    narrators: pkg.narrators.length,
    matns: pkg.matns?.length ?? 0,
    suggestedClAr: cl === null ? null : labelOfKey(cl, index).text,
  };
}

function mapDbRow(row: DbBundleRow): TraditionSummary {
  return {
    id: row.id,
    titleEn: row.title_en,
    titleAr: row.title_ar,
    generatedAt: row.generated_at,
    texts: row.hadith_count,
    books: row.book_count,
    chains: row.chain_count,
    narrators: row.narrator_count,
    matns: row.matn_count,
    suggestedClAr: row.suggested_cl_ar,
  };
}

function localSummaries(): TraditionSummary[] {
  return listTraditionIds()
    .flatMap((id) => {
      const pkg = loadTradition(id);
      return pkg === null ? [] : [summarize(pkg)];
    })
    .sort((a, b) => b.chains - a.chains || a.id.localeCompare(b.id));
}

export async function listTraditionSummaries(limit = 50): Promise<BundlePageResult> {
  "use cache";
  cacheLife("minutes");
  const dbRes = await queryDbBundles({ limit, offset: 0 });
  if (dbRes !== null) {
    return { items: dbRes.rows.map(mapDbRow), total: dbRes.total };
  }
  const local = localSummaries();
  return { items: local.slice(0, limit), total: local.length };
}

export async function searchTraditionSummaries(options: {
  q?: string;
  limit?: number;
  offset?: number;
}): Promise<BundlePageResult> {
  const limit = Math.min(Math.max(options.limit ?? 50, 1), 100);
  const offset = Math.max(options.offset ?? 0, 0);
  const q = (options.q ?? "").trim();

  const dbRes = await queryDbBundles({ q, limit, offset });
  if (dbRes !== null) {
    return { items: dbRes.rows.map(mapDbRow), total: dbRes.total };
  }

  const lower = q.toLowerCase();
  const local = localSummaries().filter(
    (b) =>
      !lower ||
      b.titleEn.toLowerCase().includes(lower) ||
      b.titleAr.includes(q) ||
      b.id.toLowerCase().includes(lower) ||
      (b.suggestedClAr ?? "").includes(q),
  );
  return { items: local.slice(offset, offset + limit), total: local.length };
}

export async function getCorpusStats(): Promise<DbCorpusStats> {
  "use cache";
  cacheLife("minutes");
  const dbStats = await getDbCorpusStats();
  if (dbStats !== null) return dbStats;
  const local = localSummaries();
  return {
    bundles: local.length,
    hadiths: local.reduce((sum, b) => sum + b.texts, 0),
    chains: local.reduce((sum, b) => sum + b.chains, 0),
  };
}
