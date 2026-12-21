"use client";

import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Edge,
  type EdgeProps,
  type EdgeTypes,
  type NodeTypes,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { memo, useCallback, useEffect, useMemo, useState, type ReactElement } from "react";
import type { BundleGraph } from "@/lib/bundle-graph";
import {
  buildContractedDag,
  buildSpanningTree,
  layoutTidyTree,
  layoutVerticalDag,
  type CleanBundle,
  type CleanNode,
  type HorizontalLayout,
  type PositionedBox,
} from "@/lib/bundle-views";
import { roundedPolylinePath } from "@/lib/edge-path";
import type { Highlight } from "@/lib/highlight";
import { PROPHET_EN } from "@/lib/i18n";
import { bookTitleFor } from "@/lib/labels";
import { narratorIdOfKey } from "@/lib/tradition-index";
import { CleanNodeView, type CleanFlowNode } from "./clean-node";
import { useExplorer } from "./explorer-context";
import type { FocusRequest } from "./explorer-state";

type ModernEdgeData = {
  path: string;
  width: number;
  diveOnly: boolean;
  secondary: boolean;
  visible: boolean;
};

type ModernFlowEdge = Edge<ModernEdgeData, "modern">;

function ModernEdgeViewImpl({ data }: EdgeProps<ModernFlowEdge>): ReactElement | null {
  if (data === undefined || !data.visible) return null;
  const cls = data.secondary
    ? "bundle-edge is-secondary"
    : data.diveOnly
      ? "bundle-edge is-dive"
      : "bundle-edge";
  return <path d={data.path} className={cls} style={{ strokeWidth: data.width }} />;
}

const ModernEdgeView = memo(ModernEdgeViewImpl);

const NODE_TYPES: NodeTypes = { clean: CleanNodeView };
const EDGE_TYPES: EdgeTypes = { modern: ModernEdgeView };
const NOOP_HOVER = (): void => {};

function verticalCurve(from: PositionedBox, to: PositionedBox): string {
  const x1 = from.x + from.width / 2;
  const y1 = from.y + from.height;
  const x2 = to.x + to.width / 2;
  const y2 = to.y;
  const dy = Math.max(28, Math.abs(y2 - y1) * 0.45);
  return `M ${x1} ${y1} C ${x1} ${y1 + dy} ${x2} ${y2 - dy} ${x2} ${y2}`;
}

function verticalSecondaryArc(from: PositionedBox, to: PositionedBox): string {
  const x1 = from.x + from.width / 2;
  const y1 = from.y + from.height;
  const x2 = to.x + to.width / 2;
  const y2 = to.y;
  const dy = Math.max(40, Math.abs(y2 - y1) * 0.5);
  const bow = x2 >= x1 ? 32 : -32;
  return `M ${x1} ${y1} C ${x1 + bow} ${y1 + dy} ${x2 + bow} ${y2 - dy} ${x2} ${y2}`;
}

function FitController({
  trigger,
  initialNodeIds,
  focus,
}: {
  trigger: string;
  initialNodeIds: readonly string[];
  focus: FocusRequest | null;
}): null {
  const { fitView } = useReactFlow();

  useEffect(() => {
    let f2 = 0;
    const f1 = requestAnimationFrame(() => {
      f2 = requestAnimationFrame(() => {
        if (initialNodeIds.length > 0) {
          void fitView({
            nodes: initialNodeIds.map((id) => ({ id })),
            duration: 220,
            padding: 0.18,
            maxZoom: 0.95,
            minZoom: 0.35,
          });
        } else {
          void fitView({ duration: 220, padding: 0.14, maxZoom: 1.05, minZoom: 0.15 });
        }
      });
    });
    return () => {
      cancelAnimationFrame(f1);
      cancelAnimationFrame(f2);
    };
  }, [trigger, initialNodeIds, fitView]);

  useEffect(() => {
    if (focus === null) return;
    let f2 = 0;
    const f1 = requestAnimationFrame(() => {
      f2 = requestAnimationFrame(() => {
        void fitView({ nodes: focus.keys.map((id) => ({ id })), duration: 320, padding: 0.35, maxZoom: 1.1 });
      });
    });
    return () => {
      cancelAnimationFrame(f1);
      cancelAnimationFrame(f2);
    };
  }, [focus, fitView]);

  return null;
}

interface ModernBundleCanvasProps {
  mode: "dag" | "tidy";
  graph: BundleGraph;
  clean: CleanBundle;
  selectedKey: string | null;
  highlight: Highlight | null;
  focus: FocusRequest | null;
  onSelectNode: (key: string) => void;
  onPaneClick: () => void;
}

function litState(lit: boolean, highlight: Highlight | null): string {
  if (highlight === null) return "";
  return lit ? "is-lit" : "is-dim";
}

export function ModernBundleCanvas(props: ModernBundleCanvasProps): ReactElement {
  const { mode, graph, clean, selectedKey, highlight, focus, onSelectNode, onPaneClick } = props;
  const { lang, enLookup } = useExplorer();
  const [backboneOnly, setBackboneOnly] = useState(true);
  const [expandedIds, setExpandedIds] = useState<ReadonlySet<string>>(() => new Set());
  const [showAllCrossLinks, setShowAllCrossLinks] = useState(false);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [dagLayouts, setDagLayouts] = useState<Readonly<Record<string, HorizontalLayout>>>({});

  const spanning = useMemo(() => buildSpanningTree(clean), [clean]);
  const expandedKey = useMemo(() => [...expandedIds].sort().join("|"), [expandedIds]);
  const dagCacheKey = `${lang}:${graph.nodes.length}:${backboneOnly ? "1" : "0"}:${expandedKey}`;

  // Design A: contracted vertical DAG, cached across mode and language toggles so switching back is 0ms.
  const dag = useMemo<CleanBundle | null>(
    () => (mode === "dag" ? buildContractedDag(clean, { backboneOnly, expandedIds }) : null),
    [mode, clean, backboneOnly, expandedIds],
  );

  const cachedDagLayout = mode === "dag" ? (dagLayouts[dagCacheKey] ?? null) : null;

  useEffect(() => {
    if (mode !== "dag" || dag === null || cachedDagLayout !== null) return;
    let cancelled = false;
    void layoutVerticalDag(dag, lang).then((laid) => {
      if (!cancelled) {
        setDagLayouts((prev) => (prev[dagCacheKey] !== undefined ? prev : { ...prev, [dagCacheKey]: laid }));
      }
    });
    return () => {
      cancelled = true;
    };
  }, [mode, dag, lang, dagCacheKey, cachedDagLayout]);

  // Design B: instant O(V) Reingold-Tilford tidy tree.
  const tidy = useMemo(
    () => (mode === "tidy" ? layoutTidyTree(spanning, { backboneOnly, expandedIds, lang }) : null),
    [mode, spanning, backboneOnly, expandedIds, lang],
  );

  const toggleExpand = useCallback((id: string): void => {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const secondaryTouchSet = useMemo(() => {
    const s = new Set<string>();
    for (const e of tidy?.secondaryEdges ?? []) {
      s.add(e.target);
    }
    return s;
  }, [tidy]);

  // Base geometry + primary edges + flowNodes NEVER depend on hoveredKey (zero mouseover churn).
  const { flowNodes, primaryEdges, boxMap, statsText, fitKey, initialNodeIds } = useMemo(() => {
    const activeNodes: CleanNode[] = [];
    const boxes: Record<string, PositionedBox> = {};
    const pEdges: ModernFlowEdge[] = [];

    if (mode === "dag" && dag !== null && cachedDagLayout !== null) {
      for (const n of dag.nodes) {
        const box = cachedDagLayout.nodes[n.key];
        if (box !== undefined) {
          activeNodes.push(n);
          boxes[n.key] = box;
        }
      }
      for (const e of dag.edges) {
        const pts = cachedDagLayout.edges[e.id];
        const from = boxes[e.source];
        const to = boxes[e.target];
        if (from === undefined || to === undefined) continue;
        const path = pts !== undefined && pts.length >= 2 ? roundedPolylinePath(pts, 10) : verticalCurve(from, to);
        const lit =
          highlight !== null &&
          (highlight.edges.has(e.id) || (highlight.nodes.has(e.source) && highlight.nodes.has(e.target)));
        pEdges.push({
          id: e.id,
          type: "modern",
          source: e.source,
          target: e.target,
          data: { path, width: e.width, diveOnly: e.diveOnly, secondary: false, visible: true },
          className: litState(lit, highlight),
          zIndex: lit ? 3 : e.diveOnly ? 1 : 0,
          focusable: false,
          selectable: false,
        });
      }
    } else if (mode === "tidy" && tidy !== null) {
      for (const n of tidy.visibleNodes) {
        const box = tidy.nodes[n.key];
        if (box !== undefined) {
          activeNodes.push(n);
          boxes[n.key] = box;
        }
      }
      for (const e of tidy.treeEdges) {
        const from = boxes[e.source];
        const to = boxes[e.target];
        if (from === undefined || to === undefined) continue;
        const lit =
          highlight !== null &&
          (highlight.edges.has(e.id) || (highlight.nodes.has(e.source) && highlight.nodes.has(e.target)));
        pEdges.push({
          id: e.id,
          type: "modern",
          source: e.source,
          target: e.target,
          data: {
            path: verticalCurve(from, to),
            width: e.width,
            diveOnly: e.diveOnly,
            secondary: false,
            visible: true,
          },
          className: litState(lit, highlight),
          zIndex: lit ? 3 : 0,
          focusable: false,
          selectable: false,
        });
      }
    }

    const hoverHandler = mode === "tidy" ? setHoveredKey : NOOP_HOVER;
    const builtNodes: CleanFlowNode[] = activeNodes.flatMap((n) => {
      const box = boxes[n.key];
      if (box === undefined) return [];
      const lit =
        highlight !== null &&
        ((n.targetKey !== null && highlight.nodes.has(n.targetKey)) || highlight.nodes.has(n.key));
      let displayLabel = n.label;
      let displayLang: "ar" | "en" = n.labelLang;
      if (lang === "en") {
        if (n.kind === "prophet") {
          displayLabel = PROPHET_EN;
          displayLang = "en";
        } else if (n.kind === "narrator" && n.targetKey !== null) {
          const nid = narratorIdOfKey(n.targetKey);
          const enName = nid === null ? undefined : enLookup.narrators[String(nid)];
          if (enName !== undefined && enName.length > 0) {
            displayLabel = enName;
            displayLang = "en";
          }
        }
      }
      const tooltipBooks = n.collectors.flatMap((c) => c.books.map((b) => bookTitleFor(b, lang, enLookup).text));
      return [
        {
          id: n.key,
          type: "clean",
          position: { x: box.x, y: box.y },
          width: box.width,
          height: box.height,
          data: {
            node: n,
            displayLabel,
            displayLang,
            tooltipBooks,
            isSelected: n.targetKey !== null && n.targetKey === selectedKey,
            hasSecondary: mode === "tidy" && secondaryTouchSet.has(n.key),
            onSelect: onSelectNode,
            onExpand: toggleExpand,
            onHover: hoverHandler,
          },
          className: litState(lit, highlight),
          style: { pointerEvents: "all" },
          draggable: false,
          connectable: false,
          selectable: false,
        },
      ];
    });

    const stats =
      mode === "dag"
        ? `${activeNodes.length} boxes · ${pEdges.length} edges (down from ${graph.nodes.length} boxes / ${graph.edges.length} edges)`
        : `${activeNodes.length} boxes · 0 tree crossings · ${tidy?.secondaryEdges.length ?? 0} secondary teacher links`;

    // For mega-bundles (>220 visible boxes), frame the top trunk around the Prophet & convergence point
    // on initial open instead of zooming out to tiny 0.15x specks across 50,000+ px width.
    const trunkIds =
      activeNodes.length > 220
        ? [...activeNodes]
            .filter((n) => n.kind === "prophet" || n.emphasis === "convergence" || n.depth <= 2)
            .sort((a, b) => a.depth - b.depth || b.chainCount - a.chainCount)
            .slice(0, 18)
            .map((n) => n.key)
        : [];

    return {
      flowNodes: builtNodes,
      primaryEdges: pEdges,
      boxMap: boxes,
      statsText: stats,
      fitKey: `${lang}:${mode}:${backboneOnly}:${expandedKey}:${activeNodes.length}`,
      initialNodeIds: trunkIds,
    };
  }, [
    lang,
    enLookup,
    mode,
    backboneOnly,
    expandedKey,
    dag,
    cachedDagLayout,
    tidy,
    highlight,
    selectedKey,
    secondaryTouchSet,
    onSelectNode,
    toggleExpand,
    graph.nodes.length,
    graph.edges.length,
  ]);

  // Only secondary Tidy Tree cross-links respond to hoveredKey.
  const flowEdges = useMemo<ModernFlowEdge[]>(() => {
    if (mode !== "tidy" || tidy === null || tidy.secondaryEdges.length === 0) {
      return primaryEdges;
    }
    const activeFocusKey = hoveredKey ?? selectedKey;
    const secEdges: ModernFlowEdge[] = [];
    for (const e of tidy.secondaryEdges) {
      const from = boxMap[e.source];
      const to = boxMap[e.target];
      if (from === undefined || to === undefined) continue;
      const touchesActive = activeFocusKey !== null && (e.source === activeFocusKey || e.target === activeFocusKey);
      const visible = showAllCrossLinks || touchesActive;
      if (!visible) continue;
      secEdges.push({
        id: `sec:${e.id}`,
        type: "modern",
        source: e.source,
        target: e.target,
        data: {
          path: verticalSecondaryArc(from, to),
          width: 1.75,
          diveOnly: e.diveOnly,
          secondary: true,
          visible: true,
        },
        className: touchesActive ? "is-lit" : "",
        zIndex: touchesActive ? 5 : 2,
        focusable: false,
        selectable: false,
      });
    }
    return secEdges.length === 0 ? primaryEdges : [...primaryEdges, ...secEdges];
  }, [mode, tidy, primaryEdges, boxMap, hoveredKey, selectedKey, showAllCrossLinks]);

  return (
    <div className="flex h-full w-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-rule bg-paper-raised px-3 py-2 text-[13px]">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded border border-rule bg-paper p-0.5">
            <button
              type="button"
              onClick={() => setBackboneOnly(true)}
              className={`rounded px-2 py-0.5 font-medium ${backboneOnly ? "bg-ink text-paper" : "text-ink-muted hover:text-ink"}`}
            >
              Backbone (≥2 chains)
            </button>
            <button
              type="button"
              onClick={() => setBackboneOnly(false)}
              className={`rounded px-2 py-0.5 font-medium ${!backboneOnly ? "bg-ink text-paper" : "text-ink-muted hover:text-ink"}`}
            >
              All chains
            </button>
          </div>
          {mode === "tidy" ? (
            <button
              type="button"
              onClick={() => setShowAllCrossLinks((v) => !v)}
              className={`rounded border px-2 py-0.5 font-medium ${
                showAllCrossLinks
                  ? "border-ochre bg-ochre-soft text-ochre"
                  : "border-rule text-ink-muted hover:border-ink-faint hover:text-ink"
              }`}
            >
              {showAllCrossLinks ? "Hide cross-links" : `Show all cross-links (${tidy?.secondaryEdges.length ?? 0})`}
            </button>
          ) : null}
          {expandedIds.size > 0 ? (
            <button
              type="button"
              onClick={() => setExpandedIds(new Set())}
              className="rounded border border-rule px-2 py-0.5 text-ink-muted hover:border-ink-faint hover:text-ink"
            >
              Collapse expanded ({expandedIds.size})
            </button>
          ) : null}
        </div>
        <span className="tabular-nums text-ink-faint">{statsText}</span>
      </div>
      <div className="relative min-h-0 flex-1">
        {mode === "dag" && cachedDagLayout === null ? (
          <div className="flex h-full items-center justify-center text-[14px] text-ink-muted">Laying out bundle…</div>
        ) : (
          <ReactFlowProvider>
            <ReactFlow
              className="bundle-flow"
              nodes={flowNodes}
              edges={flowEdges}
              nodeTypes={NODE_TYPES}
              edgeTypes={EDGE_TYPES}
              onPaneClick={onPaneClick}
              onlyRenderVisibleElements={flowNodes.length > 180}
              nodesDraggable={false}
              nodesConnectable={false}
              nodesFocusable={false}
              edgesFocusable={false}
              elementsSelectable={false}
              minZoom={0.08}
              maxZoom={2}
            >
              <Background variant={BackgroundVariant.Dots} gap={24} size={1.2} />
              <Controls showInteractive={false} position="top-left" />
              <FitController trigger={fitKey} initialNodeIds={initialNodeIds} focus={focus} />
            </ReactFlow>
          </ReactFlowProvider>
        )}
      </div>
    </div>
  );
}
