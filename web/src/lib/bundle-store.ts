/**
 * Server-only bundle loader: reads gzip-compressed bundles from Postgres (`bundles` table)
 * when DATABASE_URL is configured and reachable, falling back cleanly to static JSON files
 * in web/data/traditions.
 */
import "server-only";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync, gzipSync } from "node:zlib";
import type { QueryResultRow } from "pg";
import { db } from "./db";
import { foldSearchText } from "./i18n";
import { loadTradition, parseTradition } from "./load";
import type { TraditionPackage } from "./schema";

const ID_PATTERN = /^[a-z0-9-]+$/;
const DB_RETRY_BACKOFF_MS = 15_000;
let dbUnavailableUntil = 0;

export interface DbBundleRow {
  id: string;
  title_en: string;
  title_ar: string;
  generated_at: string;
  hadith_count: number;
  book_count: number;
  chain_count: number;
  narrator_count: number;
  matn_count: number;
  suggested_cl_ar: string | null;
  suggested_cl_en?: string | null;
}

export interface DbCorpusStats {
  bundles: number;
  hadiths: number;
  chains: number;
}

type DbQueryOutcome<T> =
  | { status: "ok"; rows: T[] }
  | { status: "missing_column" }
  | { status: "unavailable" };

/**
 * Run a Postgres query using pg's callback API so connection failures never reject a Promise
 * inside Next.js `"use cache"` (where Node 22 AggregateErrors trigger a Flight dev-deserializer crash).
 * Distinguishes Postgres 42703 (undefined column, e.g. before migration 0006) without tripping DB backoff.
 */
function runDbQuery<T extends QueryResultRow>(text: string, values: unknown[] = []): Promise<DbQueryOutcome<T>> {
  if (!process.env.DATABASE_URL || performance.now() < dbUnavailableUntil) {
    return Promise.resolve({ status: "unavailable" });
  }
  return new Promise((resolve) => {
    try {
      db().query<T>(text, values, (err, res) => {
        if (err) {
          const code = (err as { code?: unknown }).code;
          if (code === "42703") {
            dbUnavailableUntil = 0;
            resolve({ status: "missing_column" });
            return;
          }
          dbUnavailableUntil = performance.now() + DB_RETRY_BACKOFF_MS;
          resolve({ status: "unavailable" });
          return;
        }
        if (!res) {
          dbUnavailableUntil = performance.now() + DB_RETRY_BACKOFF_MS;
          resolve({ status: "unavailable" });
          return;
        }
        dbUnavailableUntil = 0;
        resolve({ status: "ok", rows: res.rows });
      });
    } catch {
      dbUnavailableUntil = performance.now() + DB_RETRY_BACKOFF_MS;
      resolve({ status: "unavailable" });
    }
  });
}

async function queryOrNull<T extends QueryResultRow>(text: string, values: unknown[] = []): Promise<T[] | null> {
  const outcome = await runDbQuery<T>(text, values);
  return outcome.status === "ok" ? outcome.rows : null;
}

/** Query paginated/searched summary rows from Postgres `bundles` table; returns null when DB is offline or empty. */
export async function queryDbBundles(options?: {
  q?: string;
  limit?: number;
  offset?: number;
}): Promise<{ rows: DbBundleRow[]; total: number } | null> {
  const q = (options?.q ?? "").trim();
  const limit = Math.min(Math.max(options?.limit ?? 50, 1), 100);
  const offset = Math.max(options?.offset ?? 0, 0);

  if (q === "") {
    const [countRes, rowsRes] = await Promise.all([
      runDbQuery<{ cnt: number }>("SELECT COUNT(*)::int AS cnt FROM bundles"),
      runDbQuery<DbBundleRow>(
        `SELECT id, title_en, title_ar, generated_at::text AS generated_at,
                hadith_count::int, book_count::int, chain_count::int,
                narrator_count::int, matn_count::int, suggested_cl_ar, suggested_cl_en
         FROM bundles
         ORDER BY chain_count DESC, id
         LIMIT $1 OFFSET $2`,
        [limit, offset],
      ),
    ]);
    if (countRes.status !== "ok") return null;
    if (rowsRes.status === "ok") {
      const total = countRes.rows[0]?.cnt ?? 0;
      return total > 0 ? { rows: rowsRes.rows, total } : null;
    }
    if (rowsRes.status === "missing_column") {
      const fallbackRows = await queryOrNull<DbBundleRow>(
        `SELECT id, title_en, title_ar, generated_at::text AS generated_at,
                hadith_count::int, book_count::int, chain_count::int,
                narrator_count::int, matn_count::int, suggested_cl_ar
         FROM bundles
         ORDER BY chain_count DESC, id
         LIMIT $1 OFFSET $2`,
        [limit, offset],
      );
      if (fallbackRows === null) return null;
      const total = countRes.rows[0]?.cnt ?? 0;
      return total > 0 ? { rows: fallbackRows, total } : null;
    }
    return null;
  }

  const tokens = foldSearchText(q).split(" ").filter(Boolean).slice(0, 5);
  if (tokens.length > 0) {
    const where = tokens.map((_, i) => `search_norm LIKE $${i + 1}`).join(" AND ");
    const patterns = tokens.map((t) => `%${t}%`);
    const [countRes, rowsRes] = await Promise.all([
      runDbQuery<{ cnt: number }>(`SELECT COUNT(*)::int AS cnt FROM bundles WHERE ${where}`, patterns),
      runDbQuery<DbBundleRow>(
        `SELECT id, title_en, title_ar, generated_at::text AS generated_at,
                hadith_count::int, book_count::int, chain_count::int,
                narrator_count::int, matn_count::int, suggested_cl_ar, suggested_cl_en
         FROM bundles
         WHERE ${where}
         ORDER BY chain_count DESC, id
         LIMIT $${tokens.length + 1} OFFSET $${tokens.length + 2}`,
        [...patterns, limit, offset],
      ),
    ]);
    if (countRes.status === "ok" && rowsRes.status === "ok") {
      return { rows: rowsRes.rows, total: countRes.rows[0]?.cnt ?? rowsRes.rows.length };
    }
    if (countRes.status !== "missing_column" && rowsRes.status !== "missing_column") {
      return null;
    }
  }

  // Fallback for schemas before migration 0006 (or queries with no folded tokens).
  const pattern = `%${q}%`;
  const legacyWhere = "(title_en || ' ' || title_ar || ' ' || coalesce(suggested_cl_ar, '') || ' ' || id) ILIKE $1";
  const [countRows, rows] = await Promise.all([
    queryOrNull<{ cnt: number }>(`SELECT COUNT(*)::int AS cnt FROM bundles WHERE ${legacyWhere}`, [pattern]),
    queryOrNull<DbBundleRow>(
      `SELECT id, title_en, title_ar, generated_at::text AS generated_at,
              hadith_count::int, book_count::int, chain_count::int,
              narrator_count::int, matn_count::int, suggested_cl_ar
       FROM bundles
       WHERE ${legacyWhere}
       ORDER BY chain_count DESC, id
       LIMIT $2 OFFSET $3`,
      [pattern, limit, offset],
    ),
  ]);
  if (countRows === null || rows === null) return null;
  return { rows, total: countRows[0]?.cnt ?? rows.length };
}

/** Aggregate corpus counts from Postgres `bundles`, or null when unavailable/empty. */
export async function getDbCorpusStats(): Promise<DbCorpusStats | null> {
  const rows = await queryOrNull<DbCorpusStats>(
    `SELECT COUNT(*)::int AS bundles,
            COALESCE(SUM(hadith_count), 0)::int AS hadiths,
            COALESCE(SUM(chain_count), 0)::int AS chains
     FROM bundles`,
  );
  const row = rows?.[0];
  if (row === undefined || row.bundles === 0) return null;
  return row;
}

export interface DbBundleHeader {
  id: string;
  title_en: string;
  title_ar: string;
  hadith_count: number;
  book_count: number;
  chain_count: number;
  narrator_count: number;
  generated_at: string;
}

/** Load lightweight header counts + title without reading payload_gz. */
export async function loadBundleHeader(id: string): Promise<DbBundleHeader | null> {
  if (!ID_PATTERN.test(id)) return null;
  const rows = await queryOrNull<DbBundleHeader>(
    `SELECT id, title_en, title_ar, hadith_count::int, book_count::int,
            chain_count::int, narrator_count::int, generated_at::text AS generated_at
     FROM bundles WHERE id = $1`,
    [id],
  );
  if (rows?.[0] !== undefined) return rows[0];
  const local = loadTradition(id);
  if (local === null) return null;
  return {
    id: local.id,
    title_en: local.title_en,
    title_ar: local.title_ar ?? "",
    hadith_count: local.hadiths.length,
    book_count: local.books.length,
    chain_count: local.chains.length,
    narrator_count: local.narrators.length,
    generated_at: local.generated_at,
  };
}

/** Zero-copy fetch of pre-compressed gzip bytes for /api/bundles/[id]. */
export async function loadBundleGzipBytes(id: string): Promise<Buffer | null> {
  if (!ID_PATTERN.test(id)) return null;
  const rows = await queryOrNull<{ payload_gz: Buffer }>("SELECT payload_gz FROM bundles WHERE id = $1", [id]);
  if (rows?.[0]?.payload_gz !== undefined) return rows[0].payload_gz;
  const file = path.join(process.cwd(), "data", "traditions", `${id}.json`);
  if (!fs.existsSync(file)) return null;
  return gzipSync(fs.readFileSync(file));
}

/** Load lightweight title metadata for <head> without decompressing payload_gz. */
export async function loadBundleTitle(id: string): Promise<{ titleEn: string; titleAr: string } | null> {
  if (!ID_PATTERN.test(id)) return null;
  const rows = await queryOrNull<{ title_en: string; title_ar: string }>(
    "SELECT title_en, title_ar FROM bundles WHERE id = $1",
    [id],
  );
  const row = rows?.[0];
  if (row !== undefined) {
    return { titleEn: row.title_en, titleAr: row.title_ar };
  }
  const local = loadTradition(id);
  return local === null ? null : { titleEn: local.title_en, titleAr: local.title_ar ?? "" };
}

/** Load one bundle package from Postgres if available, otherwise fall back to disk JSON. */
export async function loadBundle(id: string): Promise<TraditionPackage | null> {
  if (!ID_PATTERN.test(id)) return null;
  const rows = await queryOrNull<{ payload_gz: Buffer }>(
    "SELECT payload_gz FROM bundles WHERE id = $1",
    [id],
  );
  const gz = rows?.[0]?.payload_gz;
  if (gz !== undefined) {
    try {
      // Trusted pipeline-generated payload: native C++ gunzip + JSON.parse skips O(N) Zod walk on 2K-chain bundles.
      const parsed = JSON.parse(gunzipSync(gz).toString("utf-8")) as TraditionPackage;
      if (parsed && typeof parsed === "object" && parsed.schema_version === 1 && parsed.id === id) {
        return parsed;
      }
      return parseTradition(parsed, `postgres:bundles/${id}`);
    } catch {
      // Fall back to local JSON packages if a DB row is corrupt.
    }
  }
  return loadTradition(id);
}
