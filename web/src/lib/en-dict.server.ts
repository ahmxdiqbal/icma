/**
 * Server-only loader for `web/data/en-dict.json.gz`.
 * Caches both the raw gzip bytes (for zero-copy `/api/en-dict`) and the parsed dictionary,
 * reloading automatically whenever the file's mtime or size changes on disk.
 */
import "server-only";
import fs from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { sliceFromEnDict, type BundleEnLookup, type EnDict } from "./i18n";
import type { TraditionPackage } from "./schema";

interface CachedEnDict {
  mtimeMs: number;
  size: number;
  gzBytes: Buffer;
  parsed: EnDict;
}

const EMPTY_DICT: EnDict = { narrators: {}, books: {}, booksByAr: {} };

let cached: CachedEnDict | null = null;

function loadCached(): CachedEnDict | null {
  const file = path.join(process.cwd(), "data", "en-dict.json.gz");
  try {
    const stat = fs.statSync(file);
    if (cached !== null && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
      return cached;
    }
    const gzBytes = fs.readFileSync(file);
    const raw = JSON.parse(gunzipSync(gzBytes).toString("utf-8")) as Partial<EnDict>;
    const parsed: EnDict = {
      narrators: raw.narrators ?? {},
      books: raw.books ?? {},
      booksByAr: raw.booksByAr ?? {},
    };
    cached = { mtimeMs: stat.mtimeMs, size: stat.size, gzBytes, parsed };
    return cached;
  } catch {
    cached = null;
    return null;
  }
}

export function getEnDict(): EnDict {
  return loadCached()?.parsed ?? EMPTY_DICT;
}

export function getEnDictGzipBytes(): Buffer | null {
  return loadCached()?.gzBytes ?? null;
}

export function sliceBundleEnLookup(pkg: TraditionPackage): BundleEnLookup {
  return sliceFromEnDict(pkg, getEnDict());
}
