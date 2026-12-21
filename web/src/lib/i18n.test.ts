import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it } from "vitest";
import { KeyLabel } from "@/components/key-label";
import {
  LanguageProvider,
  LanguageToggle,
  readStoredLang,
  subscribeLang,
  writeStoredLang,
} from "@/components/language-provider";
import { buildBundleGraph } from "./bundle-graph";
import { buildSpanningTree, layoutTidyTree, simplifyBundle, verticalNodeSize, type CleanNode } from "./bundle-views";
import { foldSearchText, PROPHET_EN, sliceFromEnDict, type BundleEnLookup, type EnDict } from "./i18n";
import { bookTitleFor, labelOfKey, PROPHET_AR } from "./labels";
import { loadReal, makePackage, n } from "./test-fixtures";
import { buildIndex } from "./tradition-index";

function makeCleanNode(kind: CleanNode["kind"]): CleanNode {
  return {
    key: kind === "prophet" ? "prophet" : "n:1",
    targetKey: kind === "prophet" ? "prophet" : "n:1",
    kind,
    label: "x",
    labelLang: "ar",
    deathAh: null,
    gap: kind === "gap" ? "inqita" : null,
    gapCount: kind === "gap" ? 1 : 0,
    emphasis: "none",
    chainCount: 1,
    chainIds: [1],
    depth: 1,
    collectors: [],
  };
}

describe("foldSearchText", () => {
  it("strips IJMES diacritics, ayn/hamza, and lowercases Latin text", () => {
    expect(foldSearchText("ʿUbāda b. al-Ṣāmit")).toBe("ubada b. al-samit");
    expect(foldSearchText("al-Ḥasan al-Baṣrī")).toBe("al-hasan al-basri");
    expect(foldSearchText("Ṣaḥīḥ al-Bukhārī")).toBe("sahih al-bukhari");
    expect(foldSearchText("  Abū ʾl-ʿĀliya’s `chain`  ")).toBe("abu l-aliyas chain");
  });

  it("strips Arabic tashkil, tatwil, and normalizes alif variants", () => {
    expect(foldSearchText("أَحْمَدُ إِبْرَاهِيمَ آدَمُ ٱلْحَسَنُـ")).toBe("احمد ابراهيم ادم الحسن");
    expect(foldSearchText("عُبَادَةُ بْنُ الصَّامِتِ")).toBe("عبادة بن الصامت");
  });
});

describe("sliceFromEnDict", () => {
  it("extracts only narrators and books present in the package", () => {
    const dict: EnDict = {
      narrators: { "1": "Narrator One", "999": "Unused Narrator" },
      books: { "1": "Book One By ID" },
      booksByAr: { "كتاب 2": "Book Two By Arabic", "غير مستخدم": "Unused Book" },
    };
    const pkg = {
      narrators: [{ id: 1 }, { id: 2 }],
      books: [
        { id: 1, title_ar: "كتاب 1" },
        { id: 2, title_ar: "كتاب 2" },
      ],
    };
    expect(sliceFromEnDict(pkg, dict)).toEqual({
      narrators: { "1": "Narrator One" },
      booksByAr: {
        "كتاب 1": "Book One By ID",
        "كتاب 2": "Book Two By Arabic",
      },
    });
  });
});

describe("English and Arabic labels", () => {
  const index = buildIndex(makePackage({ chains: [{ id: 1, links: [n(4), n(5)] }] }));
  const lookup: BundleEnLookup = {
    narrators: { "4": "al-Ḥasan al-Baṣrī" },
    booksByAr: { "صحيح البخاري": "Ṣaḥīḥ al-Bukhārī" },
  };

  it("returns English labels for Prophet and mapped narrators in en mode, falling back to Arabic", () => {
    expect(labelOfKey("prophet", index, "en", lookup)).toEqual({ text: PROPHET_EN, lang: "en" });
    expect(labelOfKey("prophet", index, "ar", lookup)).toEqual({ text: PROPHET_AR, lang: "ar" });
    expect(labelOfKey("n:4", index, "en", lookup)).toEqual({ text: "al-Ḥasan al-Baṣrī", lang: "en" });
    expect(labelOfKey("n:4", index, "ar", lookup)).toEqual({ text: "راوي 4", lang: "ar" });
    expect(labelOfKey("n:5", index, "en", lookup)).toEqual({ text: "راوي 5", lang: "ar" });
    expect(labelOfKey("g:irsal", index, "en", lookup)).toEqual({ text: "mursal gap", lang: "en" });
  });

  it("resolves book titles in en mode with Arabic fallback", () => {
    expect(bookTitleFor("صحيح البخاري", "en", lookup)).toEqual({ text: "Ṣaḥīḥ al-Bukhārī", lang: "en" });
    expect(bookTitleFor("صحيح البخاري", "ar", lookup)).toEqual({ text: "صحيح البخاري", lang: "ar" });
    expect(bookTitleFor("كتاب غير مترجم", "en", lookup)).toEqual({ text: "كتاب غير مترجم", lang: "ar" });
  });

  it("italicizes only gap labels in KeyLabel, never English narrator or Prophet names", () => {
    const prophetHtml = renderToStaticMarkup(
      createElement(KeyLabel, { nodeKey: "prophet", index, lang: "en", enLookup: lookup }),
    );
    expect(prophetHtml).toBe("<span>The Prophet</span>");

    const narratorHtml = renderToStaticMarkup(
      createElement(KeyLabel, { nodeKey: "n:4", index, lang: "en", enLookup: lookup }),
    );
    expect(narratorHtml).toBe("<span>al-Ḥasan al-Baṣrī</span>");
    expect(narratorHtml).not.toContain("italic");

    const gapHtml = renderToStaticMarkup(
      createElement(KeyLabel, { nodeKey: "g:irsal", index, lang: "en", enLookup: lookup }),
    );
    expect(gapHtml).toContain('class="italic"');
    expect(gapHtml).toContain("mursal gap");

    const arHtml = renderToStaticMarkup(
      createElement(KeyLabel, { nodeKey: "n:4", index, lang: "ar", enLookup: lookup }),
    );
    expect(arHtml).toContain('lang="ar"');
    expect(arHtml).toContain("راوي 4");
  });
});

describe("verticalNodeSize in en vs ar", () => {
  it("uses wider compact cards for English and preserves existing Arabic dimensions", () => {
    expect(verticalNodeSize(makeCleanNode("prophet"), "ar")).toEqual({ width: 96, height: 56 });
    expect(verticalNodeSize(makeCleanNode("gap"), "ar")).toEqual({ width: 92, height: 48 });
    expect(verticalNodeSize(makeCleanNode("collapsed_chain"), "ar")).toEqual({ width: 92, height: 48 });
    expect(verticalNodeSize(makeCleanNode("narrator"), "ar")).toEqual({ width: 92, height: 84 });

    expect(verticalNodeSize(makeCleanNode("prophet"), "en")).toEqual({ width: 108, height: 56 });
    expect(verticalNodeSize(makeCleanNode("gap"), "en")).toEqual({ width: 108, height: 48 });
    expect(verticalNodeSize(makeCleanNode("collapsed_leaves"), "en")).toEqual({ width: 108, height: 48 });
    expect(verticalNodeSize(makeCleanNode("narrator"), "en")).toEqual({ width: 108, height: 84 });
  });

  it("lays out tidy tree cleanly with lang='en' card widths", () => {
    const pkg = loadReal();
    const spanning = buildSpanningTree(simplifyBundle(buildBundleGraph(pkg, buildIndex(pkg))));
    const tidyEn = layoutTidyTree(spanning, { backboneOnly: true, expandedIds: new Set(), lang: "en" });
    expect(tidyEn.nodes.prophet?.width).toBe(108);
    expect(tidyEn.width).toBeGreaterThan(400);
  });
});

describe("LanguageToggle and external language store", () => {
  const originalWindow = globalThis.window;

  afterEach(() => {
    if (originalWindow === undefined) {
      delete (globalThis as { window?: Window }).window;
    } else {
      globalThis.window = originalWindow;
    }
  });

  it("defaults to English on SSR and switches via localStorage + custom event", () => {
    const ssrHtml = renderToStaticMarkup(createElement(LanguageProvider, null, createElement(LanguageToggle)));
    expect(ssrHtml).toContain('aria-label="Language"');
    expect(ssrHtml).toContain('aria-pressed="true"');
    expect(ssrHtml).toContain(">English</button>");
    expect(ssrHtml).toContain(">العربية</button>");

    const storage = new Map<string, string>();
    const target = new EventTarget();
    const mockWindow = {
      localStorage: {
        getItem: (key: string): string | null => storage.get(key) ?? null,
        setItem: (key: string, val: string): void => {
          storage.set(key, val);
        },
      },
      addEventListener: target.addEventListener.bind(target),
      removeEventListener: target.removeEventListener.bind(target),
      dispatchEvent: target.dispatchEvent.bind(target),
    };
    (globalThis as unknown as { window: typeof mockWindow }).window = mockWindow;

    expect(readStoredLang()).toBe("en");
    let notifications = 0;
    const unsub = subscribeLang(() => {
      notifications += 1;
    });

    writeStoredLang("ar");
    expect(readStoredLang()).toBe("ar");
    expect(notifications).toBe(1);

    writeStoredLang("en");
    expect(readStoredLang()).toBe("en");
    expect(notifications).toBe(2);

    unsub();
  });
});
