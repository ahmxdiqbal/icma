/** Shared i18n types, English dictionary lookup types, and diacritic/script-folding search normalization. */

export type UiLang = "en" | "ar";

export interface EnDict {
  narrators: Readonly<Record<string, string>>;
  books: Readonly<Record<string, string>>;
  booksByAr: Readonly<Record<string, string>>;
}

export interface BundleEnLookup {
  narrators: Readonly<Record<string, string>>;
  booksByAr: Readonly<Record<string, string>>;
}

export const EMPTY_EN_LOOKUP: BundleEnLookup = { narrators: {}, booksByAr: {} };

export const PROPHET_EN = "The Prophet";

/**
 * Fold Latin IJMES diacritics, ayn/hamza signs, Arabic tashkil/tatwil, and alif variants
 * into lowercase ASCII/plain-Arabic tokens. Must match Python `fold_search_text` identically.
 */
export function foldSearchText(text: string): string {
  return text
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[ʿʾ'’‘`\u064b-\u065f\u0670\u0640]/g, "")
    .replace(/[أإآٱ]/g, "ا")
    .toLowerCase()
    .trim()
    .replace(/\s+/g, " ");
}

/** Extract only the narrator and book translations needed by a single bundle package. */
export function sliceFromEnDict(
  pkg: {
    readonly narrators: ReadonlyArray<{ readonly id: number }>;
    readonly books: ReadonlyArray<{ readonly id: number; readonly title_ar: string }>;
  },
  dict: EnDict,
): BundleEnLookup {
  const narrators: Record<string, string> = {};
  for (const n of pkg.narrators) {
    const key = String(n.id);
    const en = dict.narrators[key];
    if (en !== undefined && en.length > 0) {
      narrators[key] = en;
    }
  }
  const booksByAr: Record<string, string> = {};
  for (const b of pkg.books) {
    const en = dict.books[String(b.id)] ?? dict.booksByAr[b.title_ar];
    if (en !== undefined && en.length > 0) {
      booksByAr[b.title_ar] = en;
    }
  }
  return { narrators, booksByAr };
}
