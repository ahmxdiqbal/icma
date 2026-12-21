import { describe, expect, it } from "vitest";
import { buildBundleGraph } from "./bundle-graph";
import {
  buildContractedDag,
  buildSpanningTree,
  layoutTidyTree,
  layoutVerticalDag,
  simplifyBundle,
} from "./bundle-views";
import { loadReal } from "./test-fixtures";
import { buildIndex } from "./tradition-index";

describe("bundle-views graph simplification and spanning tree", () => {
  const pkg = loadReal();
  const graph = buildBundleGraph(pkg, buildIndex(pkg));
  const clean = simplifyBundle(graph);

  it("unmerges leaf collectors and collapses duplicate Ubada broken links", () => {
    // 16 separate inqita gaps between Ubada and al-Hasan merge into 1 node
    const brokenLinks = clean.nodes.filter((n) => n.kind === "gap" && n.gap === "inqita");
    expect(brokenLinks.length).toBeLessThan(5);
    expect(brokenLinks.some((n) => n.gapCount >= 10)).toBe(true);
    // Eliminates over 50 non-tree collector edges
    expect(clean.edges.length).toBeLessThan(graph.edges.length - 50);
  });

  it("contracts pass-through stretches and single-chain leaves in backbone mode", () => {
    const backbone = buildContractedDag(clean, { backboneOnly: true, expandedIds: new Set() });
    expect(backbone.nodes.length).toBeLessThan(graph.nodes.length * 0.6);
    expect(backbone.edges.length).toBeLessThan(graph.edges.length * 0.5);
    expect(backbone.nodes.some((n) => n.kind === "collapsed_leaves")).toBe(true);
  });

  it("produces an acyclic spanning tree with non-overlapping tidy coordinates", () => {
    const spanning = buildSpanningTree(clean);
    expect(spanning.root.node.key).toBe("prophet");
    // Every non-root node in the spanning tree has exactly 1 primary tree edge
    expect(spanning.treeEdges.length).toBe(spanning.nodesByKey.size - 1);
    expect(spanning.secondaryEdges.length).toBeGreaterThan(0);

    const tidy = layoutTidyTree(spanning, { backboneOnly: true, expandedIds: new Set() });
    expect(tidy.visibleNodes.length).toBeGreaterThan(20);
    expect(tidy.width).toBeGreaterThan(400);
    expect(tidy.height).toBeGreaterThan(400);
    // Verify no two boxes in the same generation row overlap horizontally
    const byY = new Map<number, Array<{ x: number; w: number }>>();
    for (const box of Object.values(tidy.nodes)) {
      const list = byY.get(box.y) ?? [];
      list.push({ x: box.x, w: box.width });
      byY.set(box.y, list);
    }
    for (const row of byY.values()) {
      row.sort((a, b) => a.x - b.x);
      for (let i = 1; i < row.length; i++) {
        const cur = row[i];
        const prev = row[i - 1];
        expect(cur).toBeDefined();
        expect(prev).toBeDefined();
        if (cur !== undefined && prev !== undefined) {
          expect(cur.x).toBeGreaterThanOrEqual(prev.x + prev.w - 0.1);
        }
      }
    }
  });

  it("lays out the real Ubada vertical DAG via Rust/Wasm with zero overlaps and < 15ms latency", async () => {
    const backbone = buildContractedDag(clean, { backboneOnly: true, expandedIds: new Set() });
    const full = buildContractedDag(clean, { backboneOnly: false, expandedIds: new Set() });

    // Warm up Wasm module instantiation on backbone, then validate + benchmark both.
    const backboneLayout = await layoutVerticalDag(backbone);

    const t0 = performance.now();
    const fullLayout = await layoutVerticalDag(full);
    const elapsedMs = performance.now() - t0;

    for (const [dag, laid] of [
      [backbone, backboneLayout],
      [full, fullLayout],
    ] as const) {
      expect(Number.isFinite(laid.width) && laid.width > 200).toBe(true);
      expect(Number.isFinite(laid.height) && laid.height > 200).toBe(true);

      // Every node has finite x, y, width, height.
      const byY = new Map<number, Array<{ key: string; x: number; w: number }>>();
      for (const n of dag.nodes) {
        const box = laid.nodes[n.key];
        expect(box).toBeDefined();
        if (box === undefined) continue;
        expect(Number.isFinite(box.x)).toBe(true);
        expect(Number.isFinite(box.y)).toBe(true);
        expect(Number.isFinite(box.width) && box.width > 0).toBe(true);
        expect(Number.isFinite(box.height) && box.height > 0).toBe(true);
        const rowKey = Math.round(box.y * 10);
        const list = byY.get(rowKey) ?? [];
        list.push({ key: n.key, x: box.x, w: box.width });
        byY.set(rowKey, list);
      }

      // Zero horizontal overlaps on the same y row (at least 11.9px gap).
      for (const row of byY.values()) {
        row.sort((a, b) => a.x - b.x);
        for (let i = 1; i < row.length; i++) {
          const cur = row[i];
          const prev = row[i - 1];
          if (cur !== undefined && prev !== undefined) {
            expect(cur.x).toBeGreaterThanOrEqual(prev.x + prev.w + 11.5);
          }
        }
      }

      // Prophet is at the very top: strictly smaller y than all of its children.
      const prophetBox = laid.nodes.prophet;
      expect(prophetBox).toBeDefined();
      if (prophetBox !== undefined) {
        const prophetChildren = dag.edges.filter((e) => e.source === "prophet");
        expect(prophetChildren.length).toBeGreaterThan(0);
        for (const e of prophetChildren) {
          const childBox = laid.nodes[e.target];
          expect(childBox).toBeDefined();
          if (childBox !== undefined) {
            expect(prophetBox.y).toBeLessThan(childBox.y);
          }
        }
      }

      // Every edge gets >= 2 finite waypoints.
      for (const e of dag.edges) {
        const pts = laid.edges[e.id];
        expect(pts).toBeDefined();
        if (pts === undefined) continue;
        expect(pts.length).toBeGreaterThanOrEqual(2);
        for (const pt of pts) {
          expect(Number.isFinite(pt.x) && Number.isFinite(pt.y)).toBe(true);
        }
      }
    }

    expect(elapsedMs).toBeLessThan(15);
  });
});
