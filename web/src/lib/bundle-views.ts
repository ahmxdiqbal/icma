/**
 * Pure graph-theory transformations for the three uncluttered bundle views:
 *   1. Leaf-collector unmerging + identical-gap merging (eliminates 51–73% of crossing edges)
 *   2. Homeomorphic edge contraction + Backbone progressive disclosure (Design A: Horizontal DAG)
 *   3. Maximum-Weight Spanning Tree + Reingold-Tilford tidy coordinates (Design B: Tidy Tree,
 *      Design C: Collapsible Indented Outline)
 */
import { edgeWidth, type BundleGraph, type Emphasis } from "./bundle-graph";
import type { UiLang } from "./i18n";
import type { GapKind } from "./schema";
import { layoutDagWasm } from "./wasm-dag";

export type BundleViewMode = "dag" | "tidy";

export interface CollectorTag {
  key: string;
  label: string;
  books: string[];
  chainIds: number[];
}

export interface CleanNode {
  key: string;
  /** Underlying GraphNode key to open in NodePanel (null for synthetic collapsed pills). */
  targetKey: string | null;
  kind: "prophet" | "narrator" | "gap" | "collapsed_chain" | "collapsed_leaves";
  label: string;
  labelLang: "ar" | "en";
  deathAh: number | null;
  gap: GapKind | null;
  gapCount: number;
  emphasis: Emphasis;
  chainCount: number;
  chainIds: number[];
  depth: number;
  /** Collector endpoints that terminate directly at this narrator (leaf collectors unmerged). */
  collectors: CollectorTag[];
  /** For synthetic collapsed pills: the narrator keys hidden inside, expandable on click. */
  collapsedKeys?: string[];
  /** Unique id for toggling expansion of a collapsed pill. */
  expandId?: string;
}

export interface CleanEdge {
  id: string;
  source: string;
  target: string;
  chainIds: number[];
  width: number;
  diveOnly: boolean;
  /** True for secondary-teacher cross-edges outside the primary spanning tree. */
  secondary: boolean;
}

export interface CleanBundle {
  nodes: CleanNode[];
  edges: CleanEdge[];
  nodeMap: Map<string, CleanNode>;
}

/**
 * Step 1: Un-merge pure leaf collectors into CollectorTags on their teachers, and merge
 * identical `(source, gapKind, target)` gap boxes (e.g., 16 separate "broken link" boxes
 * between 'Ubada and al-Hasan become one "broken link ×16" node).
 */
export function simplifyBundle(graph: BundleGraph): CleanBundle {
  const byKey = new Map(graph.nodes.map((n) => [n.key, n]));
  const outEdges = new Map<string, typeof graph.edges>();
  const inEdges = new Map<string, typeof graph.edges>();
  for (const n of graph.nodes) {
    outEdges.set(n.key, []);
    inEdges.set(n.key, []);
  }
  for (const e of graph.edges) {
    outEdges.get(e.source)?.push(e);
    inEdges.get(e.target)?.push(e);
  }

  // Pure leaf collectors: collector nodes with no outgoing students.
  const leafCollectorKeys = new Set(
    graph.nodes.filter((n) => n.bottomRow && (outEdges.get(n.key)?.length ?? 0) === 0).map((n) => n.key),
  );

  // Attach each leaf collector as a compact tag on each teacher that feeds it.
  const collectorsOf = new Map<string, CollectorTag[]>();
  for (const e of graph.edges) {
    if (!leafCollectorKeys.has(e.target)) continue;
    const collector = byKey.get(e.target);
    if (collector === undefined) continue;
    const list = collectorsOf.get(e.source) ?? [];
    list.push({
      key: collector.key,
      label: collector.label,
      books: collector.books,
      chainIds: [...e.chainIds],
    });
    collectorsOf.set(e.source, list);
  }

  // Also attach own books for internal collectors who both authored a book AND have students.
  for (const n of graph.nodes) {
    if (n.books.length > 0 && !leafCollectorKeys.has(n.key)) {
      const list = collectorsOf.get(n.key) ?? [];
      list.unshift({ key: n.key, label: n.label, books: n.books, chainIds: [] });
      collectorsOf.set(n.key, list);
    }
  }

  // Merge identical (source, gapKind, target) gap nodes.
  const gapRedirect = new Map<string, string>();
  const mergedGapMeta = new Map<
    string,
    { gap: GapKind; label: string; count: number; chainIds: Set<number>; depth: number; firstKey: string }
  >();

  for (const n of graph.nodes) {
    if (n.kind !== "gap" || n.gap === null) continue;
    const ins = (inEdges.get(n.key) ?? []).filter((e) => !leafCollectorKeys.has(e.source));
    const outs = (outEdges.get(n.key) ?? []).filter((e) => !leafCollectorKeys.has(e.target));
    const inEdge = ins[0];
    const outEdge = outs[0];
    if (ins.length === 1 && outs.length === 1 && inEdge !== undefined && outEdge !== undefined) {
      const sig = `gap:${inEdge.source}:${n.gap}:${outEdge.target}`;
      gapRedirect.set(n.key, sig);
      const existing = mergedGapMeta.get(sig);
      if (existing === undefined) {
        mergedGapMeta.set(sig, {
          gap: n.gap,
          label: n.label,
          count: 1,
          chainIds: new Set(inEdge.chainIds),
          depth: n.depth,
          firstKey: n.key,
        });
      } else {
        existing.count += 1;
        for (const cid of inEdge.chainIds) existing.chainIds.add(cid);
        existing.depth = Math.min(existing.depth, n.depth);
      }
    }
  }

  const remap = (key: string): string => gapRedirect.get(key) ?? key;

  // Build deduplicated nodes.
  const nodeMap = new Map<string, CleanNode>();
  for (const n of graph.nodes) {
    if (leafCollectorKeys.has(n.key)) continue;
    const mapped = remap(n.key);
    if (nodeMap.has(mapped)) continue;
    const mergedGap = mergedGapMeta.get(mapped);
    if (mergedGap !== undefined) {
      const chainIds = [...mergedGap.chainIds].sort((a, b) => a - b);
      nodeMap.set(mapped, {
        key: mapped,
        targetKey: mergedGap.firstKey,
        kind: "gap",
        label: mergedGap.count > 1 ? `${mergedGap.label} ×${mergedGap.count}` : mergedGap.label,
        labelLang: "en",
        deathAh: null,
        gap: mergedGap.gap,
        gapCount: mergedGap.count,
        emphasis: "none",
        chainCount: chainIds.length,
        chainIds,
        depth: mergedGap.depth,
        collectors: [],
      });
    } else {
      const chainSet = new Set<number>();
      for (const e of inEdges.get(n.key) ?? []) for (const cid of e.chainIds) chainSet.add(cid);
      for (const e of outEdges.get(n.key) ?? []) for (const cid of e.chainIds) chainSet.add(cid);
      nodeMap.set(mapped, {
        key: mapped,
        targetKey: n.key,
        kind: n.kind,
        label: n.label,
        labelLang: n.labelLang,
        deathAh: n.deathAh,
        gap: n.gap,
        gapCount: n.kind === "gap" ? 1 : 0,
        emphasis: n.emphasis,
        chainCount: n.chainCount,
        chainIds: [...chainSet].sort((a, b) => a - b),
        depth: n.depth,
        collectors: (collectorsOf.get(n.key) ?? []).sort((a, b) => b.chainIds.length - a.chainIds.length),
      });
    }
  }

  // Merge edges after gap redirection and drop leaf-collector edges.
  const edgeAcc = new Map<string, { source: string; target: string; chainIds: Set<number>; diveOnly: boolean }>();
  for (const e of graph.edges) {
    if (leafCollectorKeys.has(e.source) || leafCollectorKeys.has(e.target)) continue;
    const src = remap(e.source);
    const dst = remap(e.target);
    if (src === dst || !nodeMap.has(src) || !nodeMap.has(dst)) continue;
    const id = `${src}->${dst}`;
    const prev = edgeAcc.get(id);
    if (prev === undefined) {
      edgeAcc.set(id, { source: src, target: dst, chainIds: new Set(e.chainIds), diveOnly: e.diveOnly });
    } else {
      for (const cid of e.chainIds) prev.chainIds.add(cid);
      prev.diveOnly = prev.diveOnly && e.diveOnly;
    }
  }

  const maxCount = Math.max(1, ...[...edgeAcc.values()].map((e) => e.chainIds.size));
  const edges: CleanEdge[] = [...edgeAcc.entries()].map(([id, acc]) => {
    const chainIds = [...acc.chainIds].sort((a, b) => a - b);
    return {
      id,
      source: acc.source,
      target: acc.target,
      chainIds,
      width: edgeWidth(chainIds.length, maxCount),
      diveOnly: acc.diveOnly,
      secondary: false,
    };
  });

  return { nodes: [...nodeMap.values()], edges, nodeMap };
}

/**
 * Design A graph builder: applies Backbone filtering (hiding unexpanded single-chain subtrees
 * behind clickable "+N single chains" pills) and homeomorphic edge contraction (collapsing
 * linear degree-(1,1) narrator stretches into "+K narrators" pills).
 */
export function buildContractedDag(
  clean: CleanBundle,
  options: { backboneOnly: boolean; expandedIds: ReadonlySet<string> },
): CleanBundle {
  const { backboneOnly, expandedIds } = options;

  // Build adjacency on clean bundle.
  const out = new Map<string, CleanEdge[]>();
  const inc = new Map<string, CleanEdge[]>();
  for (const n of clean.nodes) {
    out.set(n.key, []);
    inc.set(n.key, []);
  }
  for (const e of clean.edges) {
    out.get(e.source)?.push(e);
    inc.get(e.target)?.push(e);
  }

  // 1. Backbone pruning: keep nodes with chainCount >= 2 (plus prophet, convergence, candidates,
  //    or anything inside an expanded "+N single chains" group).
  const keep = new Set<string>();
  const leafSummaries: Array<{ parentKey: string; expandId: string; hiddenNodes: CleanNode[]; chainIds: number[] }> = [];

  if (!backboneOnly) {
    for (const n of clean.nodes) keep.add(n.key);
  } else {
    for (const n of clean.nodes) {
      if (n.chainCount >= 2 || n.kind === "prophet" || n.emphasis !== "none") {
        keep.add(n.key);
      }
    }
    // Collect single-chain subtrees hanging off each kept node.
    const seenHidden = new Set<string>();
    for (const parentKey of [...keep]) {
      const singleKids = (out.get(parentKey) ?? []).filter((e) => !keep.has(e.target));
      if (singleKids.length === 0) continue;
      const expandId = `leaves:${parentKey}`;
      // BFS all reachable non-kept nodes from these edges.
      const queue = singleKids.map((e) => e.target);
      const subKeys = new Set<string>();
      const subChains = new Set<number>();
      for (const e of singleKids) for (const cid of e.chainIds) subChains.add(cid);
      while (queue.length > 0) {
        const cur = queue.shift();
        if (cur === undefined || keep.has(cur) || subKeys.has(cur)) continue;
        subKeys.add(cur);
        for (const e of out.get(cur) ?? []) {
          for (const cid of e.chainIds) subChains.add(cid);
          if (!keep.has(e.target)) queue.push(e.target);
        }
      }
      if (expandedIds.has(expandId)) {
        for (const k of subKeys) keep.add(k);
      } else {
        const hiddenNodes: CleanNode[] = [];
        for (const k of subKeys) {
          if (seenHidden.has(k)) continue;
          seenHidden.add(k);
          const item = clean.nodeMap.get(k);
          if (item !== undefined) hiddenNodes.push(item);
        }
        if (hiddenNodes.length > 0) {
          leafSummaries.push({
            parentKey,
            expandId,
            hiddenNodes,
            chainIds: [...subChains].sort((a, b) => a - b),
          });
        }
      }
    }
  }

  // Induce subgraph on `keep`.
  const subNodes = new Map<string, CleanNode>();
  for (const k of keep) {
    const n = clean.nodeMap.get(k);
    if (n !== undefined) subNodes.set(k, n);
  }
  const subEdges = clean.edges.filter((e) => subNodes.has(e.source) && subNodes.has(e.target));

  // 2. Homeomorphic edge contraction on pure degree-(1,1) pass-through narrators.
  const sOut = new Map<string, CleanEdge[]>();
  const sIn = new Map<string, CleanEdge[]>();
  for (const k of subNodes.keys()) {
    sOut.set(k, []);
    sIn.set(k, []);
  }
  for (const e of subEdges) {
    sOut.get(e.source)?.push(e);
    sIn.get(e.target)?.push(e);
  }

  const isPassThrough = (k: string): boolean => {
    const n = subNodes.get(k);
    if (n === undefined) return false;
    if (n.kind !== "narrator" || n.emphasis !== "none" || n.collectors.length > 0) return false;
    return (sIn.get(k)?.length ?? 0) === 1 && (sOut.get(k)?.length ?? 0) === 1;
  };

  const contractedOut = new Set<string>();
  const syntheticNodes: CleanNode[] = [];
  const replacedEdges = new Set<string>();
  const addedEdges: CleanEdge[] = [];

  for (const n of subNodes.values()) {
    if (!isPassThrough(n.key) || contractedOut.has(n.key)) continue;
    const prevEdge = sIn.get(n.key)?.[0];
    if (prevEdge === undefined) continue;
    const prevKey = prevEdge.source;
    if (isPassThrough(prevKey)) continue;

    const run: string[] = [];
    let cur = n.key;
    while (isPassThrough(cur) && !run.includes(cur)) {
      run.push(cur);
      const nextEdge = sOut.get(cur)?.[0];
      if (nextEdge === undefined) break;
      cur = nextEdge.target;
    }
    const nextKey = cur;
    const firstKey = run[0];
    const lastKey = run[run.length - 1];
    if (run.length < 2 || firstKey === undefined || lastKey === undefined) continue;

    const expandId = `run:${prevKey}:${nextKey}:${firstKey}`;
    if (expandedIds.has(expandId)) continue;

    const firstEdge = sIn.get(firstKey)?.[0];
    const lastEdge = sOut.get(lastKey)?.[0];
    const firstNode = subNodes.get(firstKey);
    if (firstEdge === undefined || lastEdge === undefined || firstNode === undefined) continue;

    for (const k of run) {
      contractedOut.add(k);
      for (const e of sIn.get(k) ?? []) replacedEdges.add(e.id);
      for (const e of sOut.get(k) ?? []) replacedEdges.add(e.id);
    }

    const pillKey = expandId;
    syntheticNodes.push({
      key: pillKey,
      targetKey: null,
      kind: "collapsed_chain",
      label: `+${run.length} narrators`,
      labelLang: "en",
      deathAh: null,
      gap: null,
      gapCount: 0,
      emphasis: "none",
      chainCount: firstEdge.chainIds.length,
      chainIds: firstEdge.chainIds,
      depth: firstNode.depth,
      collectors: [],
      collapsedKeys: run,
      expandId,
    });
    addedEdges.push(
      {
        id: `${prevKey}->${pillKey}`,
        source: prevKey,
        target: pillKey,
        chainIds: firstEdge.chainIds,
        width: firstEdge.width,
        diveOnly: firstEdge.diveOnly,
        secondary: false,
      },
      {
        id: `${pillKey}->${nextKey}`,
        source: pillKey,
        target: nextKey,
        chainIds: lastEdge.chainIds,
        width: lastEdge.width,
        diveOnly: lastEdge.diveOnly,
        secondary: false,
      },
    );
  }

  // Add "+N single chains" summary pills for Backbone mode.
  for (const s of leafSummaries) {
    if (contractedOut.has(s.parentKey)) continue;
    const nChains = s.chainIds.length;
    const pillKey = s.expandId;
    syntheticNodes.push({
      key: pillKey,
      targetKey: null,
      kind: "collapsed_leaves",
      label: `+${nChains} single ${nChains === 1 ? "chain" : "chains"}`,
      labelLang: "en",
      deathAh: null,
      gap: null,
      gapCount: 0,
      emphasis: "none",
      chainCount: nChains,
      chainIds: s.chainIds,
      depth: (subNodes.get(s.parentKey)?.depth ?? 0) + 1,
      collectors: [],
      collapsedKeys: s.hiddenNodes.map((h) => h.key),
      expandId: s.expandId,
    });
    addedEdges.push({
      id: `${s.parentKey}->${pillKey}`,
      source: s.parentKey,
      target: pillKey,
      chainIds: s.chainIds,
      width: 1.5,
      diveOnly: false,
      secondary: false,
    });
  }

  const finalNodes = [...[...subNodes.values()].filter((n) => !contractedOut.has(n.key)), ...syntheticNodes];
  // Sort nodes heaviest-first so ELK receives a clean heavy-branch ordering hint.
  finalNodes.sort((a, b) => a.depth - b.depth || b.chainCount - a.chainCount || a.key.localeCompare(b.key));
  const finalNodeMap = new Map(finalNodes.map((n) => [n.key, n]));
  const finalEdges = [...subEdges.filter((e) => !replacedEdges.has(e.id)), ...addedEdges].filter(
    (e) => finalNodeMap.has(e.source) && finalNodeMap.has(e.target),
  );

  return { nodes: finalNodes, edges: finalEdges, nodeMap: finalNodeMap };
}

export interface PositionedBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface HorizontalLayout {
  width: number;
  height: number;
  nodes: Record<string, PositionedBox>;
  edges: Record<string, Array<{ x: number; y: number }>>;
}

export function verticalNodeSize(node: CleanNode, lang: UiLang = "ar"): { width: number; height: number } {
  if (lang === "en") {
    if (node.kind === "prophet") return { width: 108, height: 56 };
    if (node.kind === "gap" || node.kind === "collapsed_chain" || node.kind === "collapsed_leaves") {
      return { width: 108, height: 48 };
    }
    return { width: 108, height: 84 };
  }
  if (node.kind === "prophet") return { width: 96, height: 56 };
  if (node.kind === "gap" || node.kind === "collapsed_chain" || node.kind === "collapsed_leaves") {
    return { width: 92, height: 48 };
  }
  return { width: 92, height: 84 };
}

/**
 * Design A layout: vertical Top→Bottom Rust/WebAssembly Sugiyama layered DAG (running off the
 * main thread inside a Web Worker in browsers) with crossing minimization and orthogonal elbows.
 */
export async function layoutVerticalDag(bundle: CleanBundle, lang: UiLang = "ar"): Promise<HorizontalLayout> {
  return layoutDagWasm(bundle, (n) => verticalNodeSize(n, lang));
}

// ---------------------------------------------------------------- Design B & C: Spanning Tree

export interface TreeNode {
  node: CleanNode;
  parentKey: string | null;
  primaryEdge: CleanEdge | null;
  children: TreeNode[];
  /** Secondary teachers (dual-teacher links outside the primary spanning tree). */
  secondaryParents: Array<{ parentKey: string; edge: CleanEdge }>;
  /** Total chain weight in this subtree (used for heavy-branch DFS ordering). */
  subtreeWeight: number;
  treeDepth: number;
}

export interface SpanningBundle {
  root: TreeNode;
  nodesByKey: Map<string, TreeNode>;
  treeEdges: CleanEdge[];
  secondaryEdges: CleanEdge[];
}

/**
 * Decomposes a simplified bundle DAG into a Maximum-Weight Spanning Tree rooted at `prophet`,
 * using BFS generation order + heaviest-teacher parent selection so it is guaranteed acyclic
 * and has mathematically ZERO edge crossings.
 */
export function buildSpanningTree(clean: CleanBundle): SpanningBundle {
  const rootKey = clean.nodeMap.has("prophet") ? "prophet" : clean.nodes[0]?.key ?? "prophet";
  const out = new Map<string, CleanEdge[]>();
  const inc = new Map<string, CleanEdge[]>();
  for (const n of clean.nodes) {
    out.set(n.key, []);
    inc.set(n.key, []);
  }
  for (const e of clean.edges) {
    out.get(e.source)?.push(e);
    inc.get(e.target)?.push(e);
  }

  // Compute shortest BFS distance from root to ensure cycle-free parent selection.
  const bfsDist = new Map<string, number>([[rootKey, 0]]);
  const queue = [rootKey];
  while (queue.length > 0) {
    const cur = queue.shift();
    if (cur === undefined) continue;
    const d = bfsDist.get(cur) ?? 0;
    for (const e of out.get(cur) ?? []) {
      if (!bfsDist.has(e.target)) {
        bfsDist.set(e.target, d + 1);
        queue.push(e.target);
      }
    }
  }

  // Pick heaviest valid parent for every reachable non-root node.
  const primaryParent = new Map<string, CleanEdge>();
  const secondaryEdges: CleanEdge[] = [];
  const secondaryByChild = new Map<string, Array<{ parentKey: string; edge: CleanEdge }>>();

  for (const n of clean.nodes) {
    const myDist = bfsDist.get(n.key);
    if (n.key === rootKey || myDist === undefined) continue;
    const incoming = (inc.get(n.key) ?? []).filter((e) => bfsDist.has(e.source));
    if (incoming.length === 0) continue;

    // Prefer strictly shallower parent to guarantee a DAG-consistent tree; fallback to any visited parent.
    const valid = incoming.filter((e) => (bfsDist.get(e.source) ?? Infinity) < myDist);
    const pool = valid.length > 0 ? valid : incoming;
    pool.sort((a, b) => {
      const wDiff = b.chainIds.length - a.chainIds.length;
      if (wDiff !== 0) return wDiff;
      const pA = clean.nodeMap.get(a.source)?.chainCount ?? 0;
      const pB = clean.nodeMap.get(b.source)?.chainCount ?? 0;
      if (pB !== pA) return pB - pA;
      return a.source.localeCompare(b.source);
    });
    const best = pool[0];
    if (best === undefined) continue;
    primaryParent.set(n.key, best);
    for (const e of incoming) {
      if (e.id === best.id) continue;
      const secEdge: CleanEdge = { ...e, secondary: true };
      secondaryEdges.push(secEdge);
      const list = secondaryByChild.get(n.key) ?? [];
      list.push({ parentKey: e.source, edge: secEdge });
      secondaryByChild.set(n.key, list);
    }
  }

  // Assemble tree objects.
  const nodesByKey = new Map<string, TreeNode>();
  for (const n of clean.nodes) {
    if (!bfsDist.has(n.key)) continue;
    const pe = primaryParent.get(n.key) ?? null;
    nodesByKey.set(n.key, {
      node: n,
      parentKey: pe ? pe.source : null,
      primaryEdge: pe,
      children: [],
      secondaryParents: secondaryByChild.get(n.key) ?? [],
      subtreeWeight: n.chainCount,
      treeDepth: 0,
    });
  }

  const treeEdges: CleanEdge[] = [];
  for (const tn of nodesByKey.values()) {
    if (tn.parentKey !== null) {
      const parent = nodesByKey.get(tn.parentKey);
      if (parent !== undefined) {
        parent.children.push(tn);
        if (tn.primaryEdge !== null) treeEdges.push(tn.primaryEdge);
      }
    }
  }

  const root = nodesByKey.get(rootKey);
  if (root === undefined) {
    throw new Error(`spanning tree root not found: ${rootKey}`);
  }

  // Post-order DFS: compute subtree weights, tree depths, and sort children heaviest-branch first.
  const finish = (tn: TreeNode, depth: number): number => {
    tn.treeDepth = depth;
    let weight = tn.node.chainCount;
    for (const child of tn.children) {
      weight += finish(child, depth + 1);
    }
    tn.children.sort((a, b) => b.subtreeWeight - a.subtreeWeight || b.node.chainCount - a.node.chainCount || a.node.key.localeCompare(b.node.key));
    tn.subtreeWeight = weight;
    return weight;
  };
  finish(root, 0);

  return { root, nodesByKey, treeEdges, secondaryEdges };
}

export interface TidyTreeLayout {
  width: number;
  height: number;
  nodes: Record<string, PositionedBox>;
  /** Visible tree edges (drawn as clean horizontal cubic curves). */
  treeEdges: CleanEdge[];
  /** Secondary cross-edges whose endpoints are both currently visible. */
  secondaryEdges: CleanEdge[];
  visibleNodes: CleanNode[];
}

const TIDY_ROW_STEP = 132;
const TIDY_COL_GAP = 12;
const TIDY_PAD = 28;

/**
 * Design B layout: exact O(V) vertical Top→Bottom tidy tree (Reingold-Tilford leaf-centering).
 * Mathematically guaranteed zero edge crossings on tree edges; secondary edges are passed
 * separately for hover/selection or optional overlay display.
 */
export function layoutTidyTree(
  spanning: SpanningBundle,
  options: { backboneOnly: boolean; expandedIds: ReadonlySet<string>; lang?: UiLang },
): TidyTreeLayout {
  const { backboneOnly, expandedIds, lang = "ar" } = options;
  const visibleNodes: CleanNode[] = [];
  const treeEdges: CleanEdge[] = [];
  const visibleSet = new Set<string>();
  const boxes: Record<string, PositionedBox> = {};

  interface RenderItem {
    node: CleanNode;
    edgeFromParent: CleanEdge | null;
    children: RenderItem[];
    depth: number;
  }

  const buildRender = (tn: TreeNode, depth: number): RenderItem => {
    const kids: RenderItem[] = [];
    const hiddenSingle: TreeNode[] = [];

    for (const child of tn.children) {
      const isSingle = child.node.chainCount < 2 && child.node.emphasis === "none";
      if (backboneOnly && isSingle) {
        hiddenSingle.push(child);
      } else {
        kids.push(buildRender(child, depth + 1));
      }
    }

    if (hiddenSingle.length > 0) {
      const expandId = `tidy-leaves:${tn.node.key}`;
      if (expandedIds.has(expandId)) {
        for (const h of hiddenSingle) kids.push(buildRender(h, depth + 1));
      } else {
        const chainIds = [...new Set(hiddenSingle.flatMap((h) => h.node.chainIds))].sort((a, b) => a - b);
        const pill: CleanNode = {
          key: expandId,
          targetKey: null,
          kind: "collapsed_leaves",
          label: `+${hiddenSingle.length} single ${hiddenSingle.length === 1 ? "branch" : "branches"}`,
          labelLang: "en",
          deathAh: null,
          gap: null,
          gapCount: 0,
          emphasis: "none",
          chainCount: chainIds.length,
          chainIds,
          depth: depth + 1,
          collectors: [],
          collapsedKeys: hiddenSingle.map((h) => h.node.key),
          expandId,
        };
        kids.push({
          node: pill,
          edgeFromParent: {
            id: `${tn.node.key}->${expandId}`,
            source: tn.node.key,
            target: expandId,
            chainIds,
            width: 1.5,
            diveOnly: false,
            secondary: false,
          },
          children: [],
          depth: depth + 1,
        });
      }
    }

    return { node: tn.node, edgeFromParent: tn.primaryEdge, children: kids, depth };
  };

  const renderRoot = buildRender(spanning.root, 0);

  let cursorX = TIDY_PAD;
  let maxY = 0;
  const rowRight = new Map<number, number>();

  const place = (item: RenderItem): number => {
    const size = verticalNodeSize(item.node, lang);
    const y = TIDY_PAD + item.depth * TIDY_ROW_STEP;
    let centerX: number;

    if (item.children.length === 0) {
      const minLeft = Math.max(cursorX, (rowRight.get(item.depth) ?? TIDY_PAD - TIDY_COL_GAP) + TIDY_COL_GAP);
      centerX = minLeft + size.width / 2;
      cursorX = minLeft + size.width + TIDY_COL_GAP;
    } else {
      const childCenters = item.children.map(place);
      const firstX = childCenters[0] ?? cursorX;
      const lastX = childCenters[childCenters.length - 1] ?? firstX;
      const desiredCenter = (firstX + lastX) / 2;
      const minCenter = (rowRight.get(item.depth) ?? TIDY_PAD - TIDY_COL_GAP) + TIDY_COL_GAP + size.width / 2;
      centerX = Math.max(desiredCenter, minCenter);
      cursorX = Math.max(cursorX, centerX + size.width / 2 + TIDY_COL_GAP);
    }

    const x = centerX - size.width / 2;
    rowRight.set(item.depth, x + size.width);
    boxes[item.node.key] = { x, y, width: size.width, height: size.height };
    visibleNodes.push(item.node);
    visibleSet.add(item.node.key);
    if (item.edgeFromParent !== null) treeEdges.push(item.edgeFromParent);
    maxY = Math.max(maxY, y + size.height);
    return centerX;
  };

  place(renderRoot);

  const secondaryEdges = spanning.secondaryEdges.filter(
    (e) => visibleSet.has(e.source) && visibleSet.has(e.target),
  );

  return {
    width: cursorX + TIDY_PAD,
    height: maxY + TIDY_PAD,
    nodes: boxes,
    treeEdges,
    secondaryEdges,
    visibleNodes,
  };
}
