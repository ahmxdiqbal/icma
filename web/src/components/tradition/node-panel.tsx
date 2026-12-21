"use client";

import type { ReactElement } from "react";
import { Ar } from "@/components/arabic";
import type { GraphNode } from "@/lib/bundle-graph";
import type { CleanNode } from "@/lib/bundle-views";
import { PROPHET_EN } from "@/lib/i18n";
import { bookTitleFor, GAP_DESCRIPTIONS, ROLE_TEXT } from "@/lib/labels";
import { bookOfChain, lookup, type TraditionIndex } from "@/lib/tradition-index";
import { ChainList } from "./chain-list";
import { useExplorer } from "./explorer-context";
import { NarratorFacts } from "./narrator-facts";
import { NodeMetrics } from "./node-metrics";

interface NodePanelProps {
  node: GraphNode;
  cleanNode: CleanNode | null;
  selectedChainId: number | null;
  onClose: () => void;
}

function roleOf(node: GraphNode, isLeaf: boolean): string {
  if (node.kind === "prophet") return "The Prophet";
  if (node.kind === "gap") return "Gap in the chain";
  const role = node.emphasis === "none" ? (isLeaf ? "Leaf narrator" : "Intermediate narrator") : ROLE_TEXT[node.emphasis].name;
  if (node.books.length === 0) return role;
  return node.emphasis === "none" ? "Collector" : `${role}, collector`;
}

function RoleNote({ node }: { node: GraphNode }): ReactElement | null {
  const note =
    node.kind === "gap" && node.gap !== null
      ? GAP_DESCRIPTIONS[node.gap]
      : node.emphasis === "none"
        ? null
        : ROLE_TEXT[node.emphasis].note;
  return note === null ? null : <p className="text-[14px] leading-snug text-ink-muted">{note}</p>;
}

function Identity({ node }: { node: GraphNode }): ReactElement {
  const { index, lang, enLookup } = useExplorer();
  const bundleNode = lookup(index.nodes, node.key, "node");
  if (bundleNode.kind === "prophet") {
    if (lang === "en") {
      return <h2 className="text-[24px] font-bold leading-snug">{PROPHET_EN}</h2>;
    }
    return (
      <h2 dir="rtl" lang="ar" className="font-arabic text-[26px] font-bold leading-snug">
        {node.label}
      </h2>
    );
  }
  if (bundleNode.kind !== "narrator") {
    return <h2 className={node.labelLang === "ar" ? "font-arabic text-[26px]" : "text-[22px] font-bold italic"}>{node.label}</h2>;
  }
  const narrator = lookup(index.narrators, bundleNode.narrator_id, "narrator");
  const enName = lang === "en" ? enLookup.narrators[String(narrator.id)] : undefined;
  if (enName !== undefined && enName.length > 0) {
    return (
      <div className="space-y-1">
        <h2 className="text-[24px] font-bold leading-snug">{enName}</h2>
        <div dir="rtl" lang="ar" className="font-arabic text-[17px] leading-relaxed text-ink-muted">
          <p>{narrator.display_name_ar}</p>
          {narrator.name_ar && narrator.name_ar !== narrator.display_name_ar ? (
            <p className="text-[15px] text-ink-faint">{narrator.name_ar}</p>
          ) : null}
        </div>
      </div>
    );
  }
  return (
    <div dir="rtl" lang="ar" className="space-y-1 font-arabic">
      <h2 className="text-[26px] font-bold leading-snug">{narrator.display_name_ar}</h2>
      <p className="text-[17px] leading-relaxed text-ink-muted">{narrator.name_ar}</p>
    </div>
  );
}

/**
 * Collect chain ids whose recorded leaf endpoint sits at this square card:
 *   1. Unmerged leaf collectors attached directly to this narrator (`cleanNode.collectors`)
 *   2. Any chain terminating right at this narrator (internal collectors or terminal leaves)
 */
function leafChainIdsFor(node: GraphNode, cleanNode: CleanNode | null, index: TraditionIndex): number[] {
  const ids = new Set<number>();
  if (cleanNode !== null) {
    for (const c of cleanNode.collectors) {
      for (const cid of c.chainIds) ids.add(cid);
    }
  }
  const bundleNode = lookup(index.nodes, node.key, "node");
  if (bundleNode.kind === "narrator") {
    const nid = bundleNode.narrator_id;
    for (const cid of bundleNode.chain_ids) {
      const chain = index.chains.get(cid);
      const last = chain?.links[chain.links.length - 1];
      if (last?.kind === "narrator" && last.narrator_id === nid) {
        ids.add(cid);
      }
    }
  }
  return [...ids].sort((a, b) => a - b);
}

interface LeafMatnGroup {
  matnId: string;
  textAr: string;
  chains: Array<{ chainId: number; bookTitleAr: string; numberInBook: number }>;
}

function groupLeafMatns(chainIds: readonly number[], index: TraditionIndex): LeafMatnGroup[] {
  const byText = new Map<string, LeafMatnGroup>();
  for (const cid of chainIds) {
    const matn = index.matnByChainId.get(cid);
    const chain = index.chains.get(cid);
    if (matn === undefined || chain === undefined) continue;
    const book = bookOfChain(index, chain);
    const hadith = lookup(index.hadiths, chain.hadith_id, "hadith");
    const existing = byText.get(matn.textAr);
    const item = { chainId: cid, bookTitleAr: book.title_ar, numberInBook: hadith.number_in_book };
    if (existing !== undefined) {
      existing.chains.push(item);
    } else {
      byText.set(matn.textAr, { matnId: matn.id, textAr: matn.textAr, chains: [item] });
    }
  }
  return [...byText.values()].sort((a, b) => b.chains.length - a.chains.length);
}

function LeafMatnSection({
  node,
  leafChainIds,
  hasNonLeafStudents,
}: {
  node: GraphNode;
  leafChainIds: readonly number[];
  hasNonLeafStudents: boolean;
}): ReactElement | null {
  const { actions, index, lang, enLookup } = useExplorer();
  if (node.kind !== "narrator") return null;

  if (leafChainIds.length === 0) {
    return (
      <section className="rounded-md border border-dashed border-rule bg-paper-sunk/60 px-3.5 py-3">
        <h3 className="text-[14px] font-bold text-ink">Matn not yet attributed</h3>
        <p className="mt-1 text-[13.5px] leading-snug text-ink-muted">
          Only leaf entries carry recorded matns. Intermediate narrators will be attributed later once Step 2 models
          compare the leaves underneath them.
        </p>
      </section>
    );
  }

  const groups = groupLeafMatns(leafChainIds, index);

  return (
    <section aria-labelledby="leaf-matns-heading" className="space-y-2.5">
      <div className="flex items-baseline justify-between gap-2">
        <h3 id="leaf-matns-heading" className="text-[15px] font-bold">
          Recorded leaf {groups.length === 1 ? "matn" : `matns (${groups.length})`}
        </h3>
        <span className="text-[12.5px] tabular-nums text-ink-faint">
          {leafChainIds.length} {leafChainIds.length === 1 ? "chain" : "chains"}
        </span>
      </div>
      {groups.length === 0 ? (
        <p className="text-[13.5px] text-ink-muted">No extracted matn recorded for the leaf chains at this box.</p>
      ) : (
        <div className="space-y-3">
          {groups.map((g) => (
            <div key={g.matnId + g.textAr.slice(0, 24)} className="rounded-md border border-rule bg-paper px-3 py-2.5">
              <div dir="rtl" lang="ar" className="font-arabic text-[18px] leading-[1.95] text-ink">
                {g.textAr}
              </div>
              <div className="mt-2 flex flex-wrap gap-1.5 border-t border-rule/60 pt-2">
                {g.chains.map((c) => {
                  const bookTitle = bookTitleFor(c.bookTitleAr, lang, enLookup);
                  return (
                    <button
                      key={c.chainId}
                      type="button"
                      onClick={() => actions.selectChain(c.chainId)}
                      title={`Highlight chain ${c.chainId} in bundle`}
                      className="rounded border border-rule px-1.5 py-0.5 text-[12px] hover:border-lapis hover:text-lapis"
                    >
                      {bookTitle.lang === "ar" ? (
                        <Ar className="text-[13px]">{bookTitle.text}</Ar>
                      ) : (
                        <span>{bookTitle.text}</span>
                      )}
                      <span className="ms-1 tabular-nums text-ink-faint">#{c.numberInBook}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}
      {hasNonLeafStudents ? (
        <p className="text-[12.5px] leading-snug text-ink-faint">
          Showing only collections ending directly here; wording passed through students below is not attributed yet.
        </p>
      ) : null}
    </section>
  );
}

function Books({ titles }: { titles: readonly string[] }): ReactElement | null {
  const { lang, enLookup } = useExplorer();
  if (titles.length === 0) return null;
  return (
    <section>
      <h3 className="mb-1 text-[15px] font-bold">Recorded in collections</h3>
      <ul className="space-y-0.5">
        {titles.map((t) => {
          const bookTitle = bookTitleFor(t, lang, enLookup);
          return (
            <li key={t}>
              {bookTitle.lang === "ar" ? (
                <Ar className="text-[17px]">{bookTitle.text}</Ar>
              ) : (
                <span className="text-[15.5px] font-medium">{bookTitle.text}</span>
              )}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export function NodePanel({ node, cleanNode, selectedChainId, onClose }: NodePanelProps): ReactElement {
  const { index } = useExplorer();
  const bundleNode = lookup(index.nodes, node.key, "node");
  const leafChainIds = leafChainIdsFor(node, cleanNode, index);
  const collectorKeySet = new Set(cleanNode?.collectors.map((c) => c.key) ?? []);
  const hasNonLeafStudents = bundleNode.student_keys.some((k) => !collectorKeySet.has(k));
  const bookTitles = [
    ...new Set([...node.books, ...(cleanNode?.collectors.flatMap((c) => c.books) ?? [])]),
  ];

  return (
    <aside
      aria-label="Selected narrator"
      className="fixed inset-x-0 bottom-0 z-20 max-h-[68dvh] overflow-y-auto border-t border-rule bg-paper-raised shadow-[0_-8px_24px_rgb(0_0_0/0.12)] md:absolute md:inset-y-0 md:left-auto md:right-0 md:max-h-none md:w-[420px] md:border-l md:border-t-0 md:shadow-none"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between border-b border-rule bg-paper-raised px-4 py-2.5">
        <span className="text-[14px] font-medium text-ink-muted">{roleOf(node, leafChainIds.length > 0)}</span>
        <button
          type="button"
          onClick={onClose}
          className="rounded px-2 py-0.5 text-[14px] text-ink-muted hover:bg-paper-sunk hover:text-ink"
        >
          Close
        </button>
      </div>
      <div className="space-y-5 px-4 py-4">
        <Identity node={node} />
        <RoleNote node={node} />
        <LeafMatnSection node={node} leafChainIds={leafChainIds} hasNonLeafStudents={hasNonLeafStudents} />
        {bundleNode.kind === "narrator" ? (
          <NarratorFacts narrator={lookup(index.narrators, bundleNode.narrator_id, "narrator")} />
        ) : null}
        <Books titles={bookTitles} />
        <NodeMetrics node={bundleNode} />
        <ChainList chainIds={bundleNode.chain_ids} selectedChainId={selectedChainId} />
      </div>
    </aside>
  );
}
