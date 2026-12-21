"use client";

import type { ReactElement } from "react";
import { useLanguage } from "@/components/language-provider";
import { useOptionalExplorer } from "@/components/tradition/explorer-context";
import { EMPTY_EN_LOOKUP, type BundleEnLookup, type UiLang } from "@/lib/i18n";
import { labelOfKey } from "@/lib/labels";
import type { TraditionIndex } from "@/lib/tradition-index";
import { Ar } from "./arabic";

interface KeyLabelProps {
  nodeKey: string;
  index: TraditionIndex;
  lang?: UiLang;
  enLookup?: BundleEnLookup;
}

/** A node key (or grouped path label) as text: English IJMES or Arabic names, italic English gap labels. */
export function KeyLabel({ nodeKey, index, lang, enLookup }: KeyLabelProps): ReactElement {
  const explorer = useOptionalExplorer();
  const language = useLanguage();
  const effectiveLang = lang ?? explorer?.lang ?? language.lang;
  const effectiveLookup = enLookup ?? explorer?.enLookup ?? EMPTY_EN_LOOKUP;
  const label = labelOfKey(nodeKey, index, effectiveLang, effectiveLookup);
  if (label.lang === "ar") return <Ar>{label.text}</Ar>;
  if (nodeKey.startsWith("g:")) return <span className="italic">{label.text}</span>;
  return <span>{label.text}</span>;
}

interface KeySequenceProps {
  keys: readonly string[];
  index: TraditionIndex;
  /** Render the final key muted, e.g. the convergence point that ends an upper path. */
  muteLast?: boolean;
}

/** Keys in transmission order, teacher to student, joined by arrows. */
export function KeySequence({ keys, index, muteLast = false }: KeySequenceProps): ReactElement {
  return (
    <>
      {keys.map((key, i) => (
        <span key={`${key}-${i}`} className={`inline-flex items-baseline gap-2 ${muteLast && i === keys.length - 1 ? "text-ink-muted" : ""}`}>
          {i > 0 ? <span aria-hidden className="text-ink-faint">&rarr;</span> : null}
          <KeyLabel nodeKey={key} index={index} />
        </span>
      ))}
    </>
  );
}
