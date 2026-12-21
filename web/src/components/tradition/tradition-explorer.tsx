"use client";

import { useCallback, useEffect, useMemo, useReducer, useState, type ReactElement } from "react";
import { useLanguage } from "@/components/language-provider";
import { simplifyBundle } from "@/lib/bundle-views";
import { chainNodeKeys, collectorKeyOf } from "@/lib/chain-path";
import { highlightFor } from "@/lib/highlight";
import { EMPTY_EN_LOOKUP } from "@/lib/i18n";
import { buildIndex, lookup, type TraditionIndex } from "@/lib/tradition-index";
import { orderedVariants } from "@/lib/variants";
import type { TraditionView } from "@/lib/view";
import { ExplorerContext, type ExplorerActions } from "./explorer-context";
import { explorerReducer, initialExplorerState, type ExplorerAction, type Tab } from "./explorer-state";
import { MatnList } from "./matn-list";
import { ModernBundleCanvas } from "./modern-bundle-canvas";
import { NodePanel } from "./node-panel";
import { SummaryStrip } from "./summary-strip";
import { VariantList } from "./variant-list";

type LayoutMode = "dag" | "tidy";

const LAYOUT_MODES: ReadonlyArray<{ id: LayoutMode; label: string; hint: string }> = [
  {
    id: "dag",
    label: "DAG (all teachers shown)",
    hint: "Shows every teacher-student link directly; leaf collectors unmerged and linear stretches collapsed.",
  },
  {
    id: "tidy",
    label: "Tidy Tree (0 crossings)",
    hint: "Pure spanning tree under each narrator's primary teacher; hover or click a narrator to reveal secondary teachers.",
  },
];

function chainAction(chainId: number, focus: boolean, index: TraditionIndex): ExplorerAction {
  const chain = lookup(index.chains, chainId, "chain");
  return {
    type: "selectChain",
    chainId,
    pathKeys: chainNodeKeys(chain, index.propheticChainIds.has(chainId)),
    fallbackNodeKey: collectorKeyOf(chain),
    focus,
  };
}

function useEscapeToClear(clear: () => void): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.key === "Escape") clear();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [clear]);
}

function TabButton({
  tab,
  current,
  label,
  onSelect,
}: {
  tab: Tab;
  current: Tab;
  label: string;
  onSelect: (t: Tab) => void;
}): ReactElement {
  const active = tab === current;
  return (
    <button
      type="button"
      role="tab"
      id={`tab-${tab}`}
      aria-selected={active}
      aria-controls={`panel-${tab}`}
      onClick={() => onSelect(tab)}
      className={`-mb-px border-b-2 px-1 pb-2 text-[17px] ${active ? "border-ink font-bold text-ink" : "border-transparent text-ink-muted hover:text-ink"}`}
    >
      {label}
    </button>
  );
}

export function TraditionExplorer({ view }: { view: TraditionView }): ReactElement {
  const { pkg, graph } = view;
  const enLookup = view.enLookup ?? EMPTY_EN_LOOKUP;
  const { lang } = useLanguage();
  const index = useMemo(() => buildIndex(pkg), [pkg]);
  const graphNodes = useMemo(() => new Map(graph.nodes.map((n) => [n.key, n])), [graph]);
  const cleanBundle = useMemo(() => simplifyBundle(graph), [graph]);
  const cleanByTarget = useMemo(
    () => new Map(cleanBundle.nodes.map((n) => [n.targetKey ?? n.key, n])),
    [cleanBundle],
  );
  const [state, dispatch] = useReducer(explorerReducer, initialExplorerState);
  // Default mega-bundles (>350 chains) to instant O(V) Tidy Tree while keeping DAG one click away.
  const [layoutMode, setLayoutMode] = useState<LayoutMode>(() => (pkg.chains.length > 350 ? "tidy" : "dag"));
  const variants = useMemo(
    () => (state.tab === "texts" ? orderedVariants(pkg, index) : []),
    [state.tab, pkg, index],
  );
  const highlight = useMemo(
    () => highlightFor(state.nodeKey, state.chainId, index),
    [state.nodeKey, state.chainId, index],
  );
  const clear = useCallback((): void => dispatch({ type: "clear" }), []);
  const handleSelectNode = useCallback((key: string): void => dispatch({ type: "selectNode", key, focus: false }), []);
  const actions = useMemo<ExplorerActions>(
    () => ({
      selectNode: (key, focus = false) => dispatch({ type: "selectNode", key, focus }),
      selectChain: (chainId, focus = false) => dispatch(chainAction(chainId, focus, index)),
      clear,
    }),
    [index, clear],
  );
  useEscapeToClear(clear);
  const selected = state.nodeKey === null ? null : (graphNodes.get(state.nodeKey) ?? null);
  const selectedClean = state.nodeKey === null ? null : (cleanByTarget.get(state.nodeKey) ?? null);
  const setTab = useCallback((tab: Tab): void => dispatch({ type: "tab", tab }), []);
  const contextValue = useMemo(
    () => ({ actions, index, enLookup, lang }),
    [actions, index, enLookup, lang],
  );

  return (
    <ExplorerContext value={contextValue}>
      <SummaryStrip pkg={pkg} />
      <div role="tablist" aria-label="Views" className="mt-6 flex gap-6 border-b border-rule">
        <TabButton tab="bundle" current={state.tab} label="Bundle" onSelect={setTab} />
        {pkg.matns && pkg.matns.length > 0 ? (
          <TabButton tab="matns" current={state.tab} label={`Matns (${pkg.matns.length})`} onSelect={setTab} />
        ) : null}
        <TabButton tab="texts" current={state.tab} label={`Full entries (${pkg.hadiths.length})`} onSelect={setTab} />
      </div>
      <section id="panel-bundle" role="tabpanel" aria-labelledby="tab-bundle" hidden={state.tab !== "bundle"} className="pt-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            role="group"
            aria-label="Bundle layout mode"
            className="inline-flex flex-wrap gap-1 rounded-md border border-rule bg-paper-raised p-1 text-[13.5px]"
          >
            {LAYOUT_MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                aria-pressed={layoutMode === m.id}
                onClick={() => setLayoutMode(m.id)}
                className={`rounded px-2.5 py-1 font-medium transition-colors ${
                  layoutMode === m.id ? "bg-lapis text-lapis-ink" : "text-ink-muted hover:bg-paper-sunk hover:text-ink"
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
          <p className="text-[13.5px] text-ink-muted">{LAYOUT_MODES.find((m) => m.id === layoutMode)?.hint}</p>
        </div>
        <div className="relative mt-3 h-[74dvh] min-h-[460px] overflow-hidden rounded-md border border-rule" data-testid="bundle-graph">
          <ModernBundleCanvas
            mode={layoutMode}
            graph={graph}
            clean={cleanBundle}
            selectedKey={state.nodeKey}
            highlight={highlight}
            focus={state.focus}
            onSelectNode={handleSelectNode}
            onPaneClick={clear}
          />
          {selected === null ? null : (
            <NodePanel
              key={selected.key}
              node={selected}
              cleanNode={selectedClean}
              selectedChainId={state.chainId}
              onClose={clear}
            />
          )}
        </div>
      </section>
      {state.tab === "matns" && pkg.matns && pkg.matns.length > 0 ? (
        <section id="panel-matns" role="tabpanel" aria-labelledby="tab-matns" className="pt-6">
          <MatnList matns={pkg.matns} />
        </section>
      ) : null}
      {state.tab === "texts" ? (
        <section id="panel-texts" role="tabpanel" aria-labelledby="tab-texts" className="pt-6">
          <VariantList variants={variants} />
        </section>
      ) : null}
    </ExplorerContext>
  );
}
