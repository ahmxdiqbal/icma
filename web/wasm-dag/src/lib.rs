//! Zero-dependency pure Rust Sugiyama layered DAG layout engine compiled to WebAssembly.
//!
//! Computes vertical Top->Bottom (`DOWN`) coordinates and orthogonal elbow edge waypoints
//! for isnad DAGs via a flat 4-byte-aligned linear-memory ABI with zero string marshaling.

use std::alloc::{alloc as std_alloc, dealloc as std_dealloc, Layout};
use std::cmp::Ordering;

/// Compact in-place O(n log n) heapsort to keep the `wasm32` binary tiny without pulling
/// multiple monomorphizations of `std`'s driftsort into linear codegen.
fn sort_by_cmp<T, F: FnMut(&T, &T) -> Ordering>(a: &mut [T], mut cmp: F) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    // Build max-heap
    for start in (0..n / 2).rev() {
        sift_down(a, start, n, &mut cmp);
    }
    // Extract elements
    for end in (1..n).rev() {
        a.swap(0, end);
        sift_down(a, 0, end, &mut cmp);
    }
}

fn sift_down<T, F: FnMut(&T, &T) -> Ordering>(
    a: &mut [T],
    mut root: usize,
    end: usize,
    cmp: &mut F,
) {
    loop {
        let child = 2 * root + 1;
        if child >= end {
            break;
        }
        let mut swap = root;
        if cmp(&a[swap], &a[child]) == Ordering::Less {
            swap = child;
        }
        if child + 1 < end && cmp(&a[swap], &a[child + 1]) == Ordering::Less {
            swap = child + 1;
        }
        if swap == root {
            return;
        }
        a.swap(root, swap);
        root = swap;
    }
}

const PADDING: f32 = 24.0;
const NODE_GAP: f32 = 12.0;
const LAYER_GAP: f32 = 48.0;
const DUMMY_WIDTH: f32 = 12.0;
const CHANNEL_MARGIN: f32 = 10.0;
const CROSSING_SWEEPS: usize = 28;
const ALIGN_SWEEPS: usize = 16;

// ---------------------------------------------------------------------------
// C-ABI linear memory allocator & entrypoint
// ---------------------------------------------------------------------------

/// Allocate `bytes` in Wasm linear memory with 4-byte alignment (safe for f32 / u32 views).
#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    let size = bytes.max(4);
    let layout = match Layout::from_size_align(size, 4) {
        Ok(l) => l,
        Err(_) => return std::ptr::null_mut(),
    };
    // SAFETY: layout has non-zero size and power-of-two alignment 4.
    unsafe { std_alloc(layout) }
}

/// Deallocate a buffer previously returned by `alloc` or `layout_dag`.
#[no_mangle]
pub extern "C" fn dealloc(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() {
        return;
    }
    let size = bytes.max(4);
    if let Ok(layout) = Layout::from_size_align(size, 4) {
        // SAFETY: caller passes pointer and byte size originally allocated with align 4.
        unsafe { std_dealloc(ptr, layout) };
    }
}

/// Lay out a directed graph packed in a single 4-byte-aligned input buffer:
///
/// Input buffer layout (all 4-byte elements, total = `3 * node_count + 3 * edge_count` words):
/// - `widths: [f32; node_count]`
/// - `heights: [f32; node_count]`
/// - `flags: [u32; node_count]` (bit 0 = `is_first`, e.g. Prophet pinned to layer 0)
/// - `edge_src: [u32; edge_count]`
/// - `edge_dst: [u32; edge_count]`
/// - `edge_thickness: [f32; edge_count]`
///
/// Output buffer layout (returned as `*mut f32`; caller must `dealloc(ptr as *mut u8, out[0] as usize * 4)`):
/// - `out[0]` = total number of `f32` elements in the output buffer
/// - `out[1]` = total graph width
/// - `out[2]` = total graph height
/// - `out[3 .. 3 + 2 * node_count]` = `(x, y)` top-left for each node `0..node_count`
/// - next `edge_count` f32s = waypoint count `k_e` for each edge `0..edge_count`
/// - remaining f32s = flat `(x0, y0, x1, y1, ...)` for each edge in order
#[no_mangle]
pub extern "C" fn layout_dag(
    node_count: usize,
    edge_count: usize,
    input_ptr: *const u8,
) -> *mut f32 {
    if node_count == 0 || input_ptr.is_null() {
        return write_output_buffer(&LayoutResult {
            width: 0.0,
            height: 0.0,
            node_xy: Vec::new(),
            edge_points: Vec::new(),
        });
    }

    let base = input_ptr as *const u32;
    // SAFETY: caller guarantees input_ptr holds `3 * node_count + 3 * edge_count` 4-byte words.
    let (widths, heights, flags, edge_src, edge_dst, edge_thickness) = unsafe {
        let w_ptr = base as *const f32;
        let h_ptr = base.add(node_count) as *const f32;
        let f_ptr = base.add(2 * node_count);
        let s_ptr = base.add(3 * node_count);
        let d_ptr = base.add(3 * node_count + edge_count);
        let t_ptr = base.add(3 * node_count + 2 * edge_count) as *const f32;

        (
            std::slice::from_raw_parts(w_ptr, node_count),
            std::slice::from_raw_parts(h_ptr, node_count),
            std::slice::from_raw_parts(f_ptr, node_count),
            std::slice::from_raw_parts(s_ptr, edge_count),
            std::slice::from_raw_parts(d_ptr, edge_count),
            std::slice::from_raw_parts(t_ptr, edge_count),
        )
    };

    let result = compute_layout(widths, heights, flags, edge_src, edge_dst, edge_thickness);
    write_output_buffer(&result)
}

fn write_output_buffer(res: &LayoutResult) -> *mut f32 {
    let total_pts: usize = res.edge_points.iter().map(|pts| pts.len()).sum();
    let total_f32 = 3 + 2 * res.node_xy.len() + res.edge_points.len() + 2 * total_pts;
    let ptr = alloc(total_f32 * 4) as *mut f32;
    if ptr.is_null() {
        return ptr;
    }
    // SAFETY: `ptr` points to `total_f32 * 4` writable 4-byte-aligned bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(ptr, total_f32) };
    out[0] = total_f32 as f32;
    out[1] = res.width;
    out[2] = res.height;

    let mut idx = 3;
    for &(x, y) in &res.node_xy {
        out[idx] = x;
        out[idx + 1] = y;
        idx += 2;
    }
    for pts in &res.edge_points {
        out[idx] = pts.len() as f32;
        idx += 1;
    }
    for pts in &res.edge_points {
        for &(x, y) in pts {
            out[idx] = x;
            out[idx + 1] = y;
            idx += 2;
        }
    }
    ptr
}

// ---------------------------------------------------------------------------
// Core Sugiyama layered DAG engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LayoutResult {
    pub width: f32,
    pub height: f32,
    pub node_xy: Vec<(f32, f32)>,
    pub edge_points: Vec<Vec<(f32, f32)>>,
}

#[derive(Clone, Copy)]
struct DagEdge {
    orig_idx: usize,
    /// Oriented source in the acyclic graph (equals orig_dst if reversed).
    src: usize,
    /// Oriented target in the acyclic graph (equals orig_src if reversed).
    dst: usize,
    thickness: f32,
    reversed: bool,
    self_loop: bool,
}

#[derive(Clone)]
struct LayeredNode {
    width: f32,
    height: f32,
    layer: usize,
    is_dummy: bool,
}

/// Full Sugiyama Top->Bottom layered layout.
pub fn compute_layout(
    widths: &[f32],
    heights: &[f32],
    flags: &[u32],
    edge_src: &[u32],
    edge_dst: &[u32],
    edge_thickness: &[f32],
) -> LayoutResult {
    let n = widths.len();
    if n == 0 {
        return LayoutResult {
            width: 0.0,
            height: 0.0,
            node_xy: Vec::new(),
            edge_points: Vec::new(),
        };
    }

    let is_first: Vec<bool> = flags.iter().map(|&f| (f & 1) != 0).collect();
    let has_any_first = is_first.iter().any(|&b| b);

    // -----------------------------------------------------------------------
    // Step 1: Cycle breaking (iterative DFS feedback-arc reversal)
    // -----------------------------------------------------------------------
    let mut edges: Vec<DagEdge> = Vec::with_capacity(edge_src.len());
    for i in 0..edge_src.len() {
        let s = edge_src[i] as usize;
        let d = edge_dst[i] as usize;
        let t = edge_thickness.get(i).copied().unwrap_or(1.5).max(0.5);
        if s >= n || d >= n {
            edges.push(DagEdge {
                orig_idx: i,
                src: 0,
                dst: 0,
                thickness: t,
                reversed: false,
                self_loop: true,
            });
            continue;
        }
        if s == d {
            edges.push(DagEdge {
                orig_idx: i,
                src: s,
                dst: d,
                thickness: t,
                reversed: false,
                self_loop: true,
            });
            continue;
        }
        // Keep `is_first` nodes as sources: if an edge enters an `is_first` node from a non-first
        // node, reverse it immediately so `is_first` stays at layer 0.
        if is_first[d] && !is_first[s] {
            edges.push(DagEdge {
                orig_idx: i,
                src: d,
                dst: s,
                thickness: t,
                reversed: true,
                self_loop: false,
            });
        } else {
            edges.push(DagEdge {
                orig_idx: i,
                src: s,
                dst: d,
                thickness: t,
                reversed: false,
                self_loop: false,
            });
        }
    }

    break_cycles(n, &is_first, &mut edges);

    // -----------------------------------------------------------------------
    // Step 2: Layer assignment (longest-path + span-tightening promotion/demotion)
    // -----------------------------------------------------------------------
    let ranks = assign_layers(n, &is_first, has_any_first, &edges);
    let num_layers = ranks.iter().copied().max().unwrap_or(0) + 1;

    // -----------------------------------------------------------------------
    // Step 3: Insert dummy nodes for long edges spanning >1 layer
    // -----------------------------------------------------------------------
    let mut lnodes: Vec<LayeredNode> = Vec::with_capacity(n + edges.len());
    for i in 0..n {
        lnodes.push(LayeredNode {
            width: widths[i].max(1.0),
            height: heights[i].max(1.0),
            layer: ranks[i],
            is_dummy: false,
        });
    }

    // For each original edge, store its chain of layered node IDs: [src, d1, d2, ..., dst].
    let mut edge_chains: Vec<Vec<usize>> = Vec::with_capacity(edges.len());
    // Unit-length edges between adjacent layers: `(u, v, thickness, is_dummy_to_dummy)`.
    let mut unit_edges: Vec<(usize, usize, f32, bool)> = Vec::with_capacity(edges.len() * 2);

    for e in &edges {
        if e.self_loop {
            edge_chains.push(vec![e.src]);
            continue;
        }
        let r_s = ranks[e.src];
        let r_d = ranks[e.dst];
        debug_assert!(r_d > r_s);
        let span = r_d - r_s;
        let mut chain = Vec::with_capacity(span + 1);
        chain.push(e.src);
        let mut prev = e.src;
        for step in 1..span {
            let dummy_id = lnodes.len();
            lnodes.push(LayeredNode {
                width: DUMMY_WIDTH,
                height: 0.0,
                layer: r_s + step,
                is_dummy: true,
            });
            let both_dummy = prev >= n;
            unit_edges.push((prev, dummy_id, e.thickness, both_dummy));
            chain.push(dummy_id);
            prev = dummy_id;
        }
        unit_edges.push((prev, e.dst, e.thickness, false));
        chain.push(e.dst);
        edge_chains.push(chain);
    }

    let total_nodes = lnodes.len();
    let mut out_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); total_nodes];
    let mut in_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); total_nodes];
    for &(u, v, _t, both_dummy) in &unit_edges {
        let w = if both_dummy { 4.0 } else { 1.0 };
        out_adj[u].push((v, w));
        in_adj[v].push((u, w));
    }

    // Initial layer lists: preserve input order for real nodes (heaviest-branch first),
    // and insert dummy nodes near their parent's initial position.
    let mut layers: Vec<Vec<usize>> = vec![Vec::new(); num_layers];
    for (id, ln) in lnodes.iter().enumerate() {
        layers[ln.layer].push(id);
    }

    // -----------------------------------------------------------------------
    // Step 4: Crossing minimization (28 sweeps barycenter/median + transpose)
    // -----------------------------------------------------------------------
    minimize_crossings(&mut layers, &in_adj, &out_adj, total_nodes);

    // -----------------------------------------------------------------------
    // Step 5: Horizontal coordinate assignment (PAVA weighted alignment)
    // -----------------------------------------------------------------------
    let mut x_center = assign_x_coordinates(&layers, &lnodes, &in_adj, &out_adj, total_nodes);

    // Shift all x so minimum left edge (real or dummy) sits exactly at PADDING.
    let mut min_left = f32::INFINITY;
    for (id, ln) in lnodes.iter().enumerate() {
        let left = x_center[id] - ln.width * 0.5;
        if left < min_left {
            min_left = left;
        }
    }
    if !min_left.is_finite() {
        min_left = 0.0;
    }
    let shift_x = PADDING - min_left;
    let mut max_right = PADDING;
    for (id, ln) in lnodes.iter().enumerate() {
        x_center[id] += shift_x;
        let right = x_center[id] + ln.width * 0.5;
        if right > max_right {
            max_right = right;
        }
    }

    // -----------------------------------------------------------------------
    // Step 6: Vertical layer coordinates & orthogonal elbow edge routing
    // -----------------------------------------------------------------------
    let mut layer_height = vec![0.0_f32; num_layers];
    for (l_idx, layer) in layers.iter().enumerate() {
        let mut max_h = 0.0_f32;
        for &id in layer {
            if !lnodes[id].is_dummy && lnodes[id].height > max_h {
                max_h = lnodes[id].height;
            }
        }
        layer_height[l_idx] = max_h;
    }

    let mut layer_y = vec![0.0_f32; num_layers];
    let mut cur_y = PADDING;
    for l_idx in 0..num_layers {
        layer_y[l_idx] = cur_y;
        cur_y += layer_height[l_idx] + LAYER_GAP;
    }
    let graph_height = if num_layers > 0 {
        layer_y[num_layers - 1] + layer_height[num_layers - 1] + PADDING
    } else {
        0.0
    };
    let graph_width = max_right + PADDING;

    let mut node_xy = vec![(0.0_f32, 0.0_f32); n];
    for i in 0..n {
        let ln = &lnodes[i];
        let x = x_center[i] - ln.width * 0.5;
        let y = layer_y[ln.layer];
        node_xy[i] = (x, y);
    }

    let edge_points = route_orthogonal_edges(
        &edges,
        &edge_chains,
        &lnodes,
        &x_center,
        &layer_y,
        &layer_height,
        &node_xy,
        num_layers,
    );

    LayoutResult {
        width: graph_width,
        height: graph_height,
        node_xy,
        edge_points,
    }
}

// ---------------------------------------------------------------------------
// Step 1: Iterative DFS cycle breaking
// ---------------------------------------------------------------------------

fn break_cycles(n: usize, is_first: &[bool], edges: &mut [DagEdge]) {
    let mut out_edges: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];
    for (ei, e) in edges.iter().enumerate() {
        if e.self_loop {
            continue;
        }
        out_edges[e.src].push(ei);
        in_deg[e.dst] += 1;
    }

    // Visit order: is_first nodes first, then zero-indegree roots, then remaining nodes.
    let mut visit_order: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        if is_first[i] {
            visit_order.push(i);
        }
    }
    for i in 0..n {
        if !is_first[i] && in_deg[i] == 0 {
            visit_order.push(i);
        }
    }
    for i in 0..n {
        if !is_first[i] && in_deg[i] > 0 {
            visit_order.push(i);
        }
    }

    // 0 = unvisited, 1 = on stack (gray), 2 = finished (black)
    let mut state = vec![0u8; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut to_reverse: Vec<usize> = Vec::new();

    for start in visit_order {
        if state[start] != 0 {
            continue;
        }
        state[start] = 1;
        stack.push((start, 0));

        while let Some((u, next_idx)) = stack.last_mut() {
            let u_val = *u;
            let ei_opt = out_edges[u_val].get(*next_idx).copied();
            if let Some(ei) = ei_opt {
                *next_idx += 1;
                let v = edges[ei].dst;
                match state[v] {
                    0 => {
                        state[v] = 1;
                        stack.push((v, 0));
                    }
                    1 => {
                        // Back-edge creates a cycle: mark for reversal.
                        to_reverse.push(ei);
                    }
                    _ => {}
                }
            } else {
                state[u_val] = 2;
                stack.pop();
            }
        }
    }

    for ei in to_reverse {
        let e = &mut edges[ei];
        std::mem::swap(&mut e.src, &mut e.dst);
        e.reversed = !e.reversed;
    }
}

// ---------------------------------------------------------------------------
// Step 2: Longest-path layering + greedy span tightening
// ---------------------------------------------------------------------------

fn assign_layers(
    n: usize,
    is_first: &[bool],
    has_any_first: bool,
    edges: &[DagEdge],
) -> Vec<usize> {
    let mut out_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    let mut in_adj: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
    let mut in_deg = vec![0usize; n];

    for e in edges {
        if e.self_loop {
            continue;
        }
        let w = 1.0 + e.thickness * 0.2;
        out_adj[e.src].push((e.dst, w));
        in_adj[e.dst].push((e.src, w));
        in_deg[e.dst] += 1;
    }

    // Kahn's topological sort
    let mut queue: Vec<usize> = Vec::with_capacity(n);
    for i in 0..n {
        if in_deg[i] == 0 {
            queue.push(i);
        }
    }
    let mut topo = Vec::with_capacity(n);
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        topo.push(u);
        for &(v, _) in &out_adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push(v);
            }
        }
    }
    // Defensive fallback if any node remained unvisited (should never happen after break_cycles)
    if topo.len() < n {
        let mut seen = vec![false; n];
        for &u in &topo {
            seen[u] = true;
        }
        for i in 0..n {
            if !seen[i] {
                topo.push(i);
            }
        }
    }

    // Initial longest-path assignment
    let mut rank = vec![0usize; n];
    for &u in &topo {
        let r_u = rank[u];
        for &(v, _) in &out_adj[u] {
            if rank[v] <= r_u {
                rank[v] = r_u + 1;
            }
        }
    }

    // Iterative span tightening: push sources/high-out-degree nodes down toward their children,
    // and pull high-in-degree nodes up toward their parents, while respecting `is_first == 0`
    // and `rank[v] >= rank[u] + 1`.
    for _pass in 0..24 {
        let mut changed = false;

        // Bottom-up pass: demote nodes that have more outgoing weight than incoming weight
        // (or zero incoming edges when `has_any_first` so secondary roots don't crowd layer 0).
        for &u in topo.iter().rev() {
            if is_first[u] || out_adj[u].is_empty() {
                continue;
            }
            let min_child = out_adj[u]
                .iter()
                .map(|&(c, _)| rank[c])
                .min()
                .unwrap_or(rank[u] + 1);
            if min_child == 0 {
                continue;
            }
            let max_allowed = min_child - 1;
            let in_w: f32 = in_adj[u].iter().map(|&(_, w)| w).sum();
            let out_w: f32 = out_adj[u].iter().map(|&(_, w)| w).sum();

            if max_allowed > rank[u] && (out_w > in_w || (in_adj[u].is_empty() && has_any_first)) {
                rank[u] = max_allowed;
                changed = true;
            }
        }

        // Top-down pass: promote nodes with strictly more incoming weight than outgoing weight.
        for &u in &topo {
            if is_first[u] || in_adj[u].is_empty() {
                continue;
            }
            let max_parent = in_adj[u]
                .iter()
                .map(|&(p, _)| rank[p])
                .max()
                .unwrap_or(0);
            let min_allowed = max_parent + 1;
            let in_w: f32 = in_adj[u].iter().map(|&(_, w)| w).sum();
            let out_w: f32 = out_adj[u].iter().map(|&(_, w)| w).sum();

            if min_allowed < rank[u] && in_w >= out_w {
                rank[u] = min_allowed;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    // Normalize minimum rank to 0 (is_first is already 0).
    let min_rank = rank.iter().copied().min().unwrap_or(0);
    if min_rank > 0 {
        for r in &mut rank {
            *r -= min_rank;
        }
    }

    rank
}

// ---------------------------------------------------------------------------
// Step 4: Crossing minimization (barycenter + median + adjacent transpose)
// ---------------------------------------------------------------------------

fn minimize_crossings(
    layers: &mut [Vec<usize>],
    in_adj: &[Vec<(usize, f32)>],
    out_adj: &[Vec<(usize, f32)>],
    total_nodes: usize,
) {
    let num_layers = layers.len();
    if num_layers <= 1 {
        return;
    }

    let mut pos = vec![0usize; total_nodes];
    refresh_positions(layers, &mut pos);

    let mut best_layers = layers.to_vec();
    let mut best_crossings = total_graph_crossings(layers, out_adj, &pos);
    if best_crossings == 0 {
        return;
    }

    for sweep in 0..CROSSING_SWEEPS {
        let use_median = sweep % 3 == 2;
        if sweep % 2 == 0 {
            // Downward sweep: order layer `l` by parents in `l - 1`
            for l in 1..num_layers {
                let fixed_len = layers[l - 1].len();
                order_layer_by_neighbors(&mut layers[l], in_adj, &pos, fixed_len, use_median);
                update_layer_positions(&layers[l], &mut pos);
            }
        } else {
            // Upward sweep: order layer `l` by children in `l + 1`
            for l in (0..num_layers - 1).rev() {
                let fixed_len = layers[l + 1].len();
                order_layer_by_neighbors(&mut layers[l], out_adj, &pos, fixed_len, use_median);
                update_layer_positions(&layers[l], &mut pos);
            }
        }

        // Adjacent-transpose local refinement across all layers
        transpose_refine(layers, in_adj, out_adj, &mut pos);

        let cur = total_graph_crossings(layers, out_adj, &pos);
        if cur < best_crossings {
            best_crossings = cur;
            best_layers = layers.to_vec();
            if best_crossings == 0 {
                break;
            }
        }
    }

    layers.clone_from_slice(&best_layers);
}

fn refresh_positions(layers: &[Vec<usize>], pos: &mut [usize]) {
    for layer in layers {
        update_layer_positions(layer, pos);
    }
}

fn update_layer_positions(layer: &[usize], pos: &mut [usize]) {
    for (idx, &id) in layer.iter().enumerate() {
        pos[id] = idx;
    }
}

fn order_layer_by_neighbors(
    layer: &mut [usize],
    adj: &[Vec<(usize, f32)>],
    pos: &[usize],
    fixed_len: usize,
    use_median: bool,
) {
    let k = layer.len();
    if k <= 1 {
        return;
    }
    let scale = (fixed_len.max(1) as f32) / (k as f32);
    let mut keys: Vec<(f32, usize, usize)> = Vec::with_capacity(k);
    let mut nbr_pos: Vec<usize> = Vec::new();

    for (cur_idx, &u) in layer.iter().enumerate() {
        let nbrs = &adj[u];
        let score = if nbrs.is_empty() {
            // Keep unattached nodes near their proportional current slot instead of snapping to 0.
            (cur_idx as f32 + 0.5) * scale
        } else if use_median {
            nbr_pos.clear();
            for &(v, _) in nbrs {
                nbr_pos.push(pos[v]);
            }
            sort_by_cmp(&mut nbr_pos, usize::cmp);
            let m = nbr_pos.len();
            if m % 2 == 1 {
                nbr_pos[m / 2] as f32
            } else {
                (nbr_pos[m / 2 - 1] + nbr_pos[m / 2]) as f32 * 0.5
            }
        } else {
            let mut sum = 0.0_f32;
            let mut w_sum = 0.0_f32;
            for &(v, w) in nbrs {
                sum += (pos[v] as f32) * w;
                w_sum += w;
            }
            sum / w_sum
        };
        keys.push((score, cur_idx, u));
    }

    sort_by_cmp(&mut keys, |a, b| {
        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
    });

    for (i, &(_, _, u)) in keys.iter().enumerate() {
        layer[i] = u;
    }
}

/// Pairwise crossing count between two adjacent nodes `u` (before `v`) considering neighbors in one side.
fn pair_crossings_side(u: usize, v: usize, adj: &[Vec<(usize, f32)>], pos: &[usize]) -> usize {
    let nu = &adj[u];
    let nv = &adj[v];
    if nu.is_empty() || nv.is_empty() {
        return 0;
    }
    let mut cross = 0usize;
    for &(a, _) in nu {
        let pa = pos[a];
        for &(b, _) in nv {
            if pa > pos[b] {
                cross += 1;
            }
        }
    }
    cross
}

fn transpose_refine(
    layers: &mut [Vec<usize>],
    in_adj: &[Vec<(usize, f32)>],
    out_adj: &[Vec<(usize, f32)>],
    pos: &mut [usize],
) {
    let num_layers = layers.len();
    for _iter in 0..4 {
        let mut improved = false;
        for l in 0..num_layers {
            let k = layers[l].len();
            if k <= 1 {
                continue;
            }
            for i in 0..k - 1 {
                let u = layers[l][i];
                let v = layers[l][i + 1];
                let before = pair_crossings_side(u, v, in_adj, pos)
                    + pair_crossings_side(u, v, out_adj, pos);
                let after = pair_crossings_side(v, u, in_adj, pos)
                    + pair_crossings_side(v, u, out_adj, pos);
                if after < before {
                    layers[l].swap(i, i + 1);
                    pos[v] = i;
                    pos[u] = i + 1;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Exact bilayer crossing count between `layer_top` and `layer_bot` via a Fenwick tree.
fn bilayer_crossings(
    layer_top: &[usize],
    bot_len: usize,
    out_adj: &[Vec<(usize, f32)>],
    pos: &[usize],
) -> usize {
    if layer_top.is_empty() || bot_len <= 1 {
        return 0;
    }
    let mut bit = vec![0usize; bot_len + 1];
    let mut seen_edges = 0usize;
    let mut crossings = 0usize;
    let mut targets: Vec<usize> = Vec::new();

    for &u in layer_top {
        targets.clear();
        for &(v, _) in &out_adj[u] {
            targets.push(pos[v]);
        }
        // Sort ascending so edges sharing `u` don't count as crossing each other.
        sort_by_cmp(&mut targets, usize::cmp);
        for &t in &targets {
            // Number of previously inserted edges with target strictly greater than `t`
            let le = fenwick_sum(&bit, t + 1);
            crossings += seen_edges - le;
        }
        for &t in &targets {
            fenwick_add(&mut bit, t + 1, 1);
            seen_edges += 1;
        }
    }
    crossings
}

fn fenwick_add(bit: &mut [usize], mut i: usize, delta: usize) {
    let n = bit.len();
    while i < n {
        bit[i] += delta;
        i += i & i.wrapping_neg();
    }
}

fn fenwick_sum(bit: &[usize], mut i: usize) -> usize {
    let mut sum = 0usize;
    while i > 0 {
        sum += bit[i];
        i -= i & i.wrapping_neg();
    }
    sum
}

fn total_graph_crossings(
    layers: &[Vec<usize>],
    out_adj: &[Vec<(usize, f32)>],
    pos: &[usize],
) -> usize {
    let mut total = 0usize;
    for l in 0..layers.len().saturating_sub(1) {
        total += bilayer_crossings(&layers[l], layers[l + 1].len(), out_adj, pos);
    }
    total
}

// ---------------------------------------------------------------------------
// Step 5: Horizontal coordinate assignment via weighted PAVA projection
// ---------------------------------------------------------------------------

struct PavaBlock {
    sum_wz: f32,
    sum_w: f32,
    start: usize,
    end: usize,
}

/// Solves `min sum_i w[i] * (x[i] - target[i])^2` subject to
/// `x[i+1] - x[i] >= min_sep[i]` exactly in O(k) via Pool Adjacent Violators.
fn project_layer_pava(
    layer: &[usize],
    lnodes: &[LayeredNode],
    targets: &[f32],
    weights: &[f32],
    x_center: &mut [f32],
) {
    let k = layer.len();
    if k == 0 {
        return;
    }
    if k == 1 {
        x_center[layer[0]] = targets[0];
        return;
    }

    let mut offsets = vec![0.0_f32; k];
    for i in 1..k {
        let prev_w = lnodes[layer[i - 1]].width;
        let cur_w = lnodes[layer[i]].width;
        offsets[i] = offsets[i - 1] + (prev_w + cur_w) * 0.5 + NODE_GAP;
    }

    let mut stack: Vec<PavaBlock> = Vec::with_capacity(k);
    for i in 0..k {
        let z_target = targets[i] - offsets[i];
        let w = weights[i].max(1e-4);
        stack.push(PavaBlock {
            sum_wz: w * z_target,
            sum_w: w,
            start: i,
            end: i,
        });

        while stack.len() >= 2 {
            let len = stack.len();
            let prev_mean = stack[len - 2].sum_wz / stack[len - 2].sum_w;
            let cur_mean = stack[len - 1].sum_wz / stack[len - 1].sum_w;
            if prev_mean > cur_mean {
                let top = stack.pop().unwrap();
                let prev = stack.last_mut().unwrap();
                prev.sum_wz += top.sum_wz;
                prev.sum_w += top.sum_w;
                prev.end = top.end;
            } else {
                break;
            }
        }
    }

    for blk in &stack {
        let z_val = blk.sum_wz / blk.sum_w;
        for i in blk.start..=blk.end {
            x_center[layer[i]] = z_val + offsets[i];
        }
    }

    // Floating-point safety sweep: strictly enforce minimum gap >= NODE_GAP.
    for i in 1..k {
        let prev_id = layer[i - 1];
        let cur_id = layer[i];
        let min_x = x_center[prev_id] + (lnodes[prev_id].width + lnodes[cur_id].width) * 0.5 + NODE_GAP;
        if x_center[cur_id] < min_x {
            x_center[cur_id] = min_x;
        }
    }
}

fn assign_x_coordinates(
    layers: &[Vec<usize>],
    lnodes: &[LayeredNode],
    in_adj: &[Vec<(usize, f32)>],
    out_adj: &[Vec<(usize, f32)>],
    total_nodes: usize,
) -> Vec<f32> {
    let mut x_center = vec![0.0_f32; total_nodes];

    // Initial placement: tightly pack each layer centered around x = 0.
    for layer in layers {
        if layer.is_empty() {
            continue;
        }
        let mut cursor = 0.0_f32;
        for (i, &id) in layer.iter().enumerate() {
            if i > 0 {
                cursor += NODE_GAP;
            }
            let w = lnodes[id].width;
            x_center[id] = cursor + w * 0.5;
            cursor += w;
        }
        let half = cursor * 0.5;
        for &id in layer {
            x_center[id] -= half;
        }
    }

    let num_layers = layers.len();
    if num_layers <= 1 {
        return x_center;
    }

    let mut targets: Vec<f32> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();

    for sweep in 0..ALIGN_SWEEPS {
        // 1. Downward pass: align layer `l` under parents in `l - 1`
        for l in 1..num_layers {
            let layer = &layers[l];
            targets.clear();
            weights.clear();
            for &u in layer {
                let (t, w) = compute_target_x(u, &x_center, &in_adj[u], &[], sweep >= 4, lnodes[u].is_dummy);
                targets.push(t);
                weights.push(w);
            }
            project_layer_pava(layer, lnodes, &targets, &weights, &mut x_center);
        }

        // 2. Upward pass: center parents in `l` over children in `l + 1`
        for l in (0..num_layers - 1).rev() {
            let layer = &layers[l];
            targets.clear();
            weights.clear();
            for &u in layer {
                let (t, w) = compute_target_x(u, &x_center, &[], &out_adj[u], sweep >= 4, lnodes[u].is_dummy);
                targets.push(t);
                weights.push(w);
            }
            project_layer_pava(layer, lnodes, &targets, &weights, &mut x_center);
        }

        // 3. Bidirectional balancing pass: pull toward BOTH parents and children simultaneously
        for l in 0..num_layers {
            let layer = &layers[l];
            targets.clear();
            weights.clear();
            for &u in layer {
                let (t, w) = compute_target_x(u, &x_center, &in_adj[u], &out_adj[u], true, lnodes[u].is_dummy);
                targets.push(t);
                weights.push(w);
            }
            project_layer_pava(layer, lnodes, &targets, &weights, &mut x_center);
        }
    }

    x_center
}

fn compute_target_x(
    u: usize,
    x_center: &[f32],
    up_nbrs: &[(usize, f32)],
    down_nbrs: &[(usize, f32)],
    blend_current: bool,
    is_dummy: bool,
) -> (f32, f32) {
    let mut sum = 0.0_f32;
    let mut w_sum = 0.0_f32;

    for &(v, w) in up_nbrs {
        sum += x_center[v] * w;
        w_sum += w;
    }
    for &(v, w) in down_nbrs {
        sum += x_center[v] * w;
        w_sum += w;
    }

    if w_sum <= 0.0 {
        // No neighbors in the active direction: softly keep current x.
        return (x_center[u], 0.05);
    }

    let ideal = sum / w_sum;
    let target = if blend_current {
        0.75 * ideal + 0.25 * x_center[u]
    } else {
        ideal
    };
    let priority = if is_dummy { 4.0 } else { w_sum.min(6.0) };
    (target, priority)
}

// ---------------------------------------------------------------------------
// Step 6: Orthogonal elbow edge routing with per-gap track packing
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct GapBusGroup {
    source_id: usize,
    x_min: f32,
    x_max: f32,
    track: usize,
}

#[allow(clippy::too_many_arguments)]
fn route_orthogonal_edges(
    edges: &[DagEdge],
    edge_chains: &[Vec<usize>],
    lnodes: &[LayeredNode],
    x_center: &[f32],
    layer_y: &[f32],
    layer_height: &[f32],
    node_xy: &[(f32, f32)],
    num_layers: usize,
) -> Vec<Vec<(f32, f32)>> {
    // For each inter-layer gap `g` (between layer `g` and `g+1`), group horizontal jogs by
    // source node `a` so fan-outs share a crisp comb bus while distinct overlapping sources get
    // separate tracks (interval graph coloring).
    let num_gaps = num_layers.saturating_sub(1);
    let mut gap_groups: Vec<Vec<GapBusGroup>> = vec![Vec::new(); num_gaps];

    for (ei, e) in edges.iter().enumerate() {
        if e.self_loop {
            continue;
        }
        let chain = &edge_chains[ei];
        for seg in chain.windows(2) {
            let a = seg[0];
            let b = seg[1];
            let xa = x_center[a];
            let xb = x_center[b];
            if (xa - xb).abs() <= 0.5 {
                continue;
            }
            let g = lnodes[a].layer;
            if g >= num_gaps {
                continue;
            }
            let lo = xa.min(xb);
            let hi = xa.max(xb);
            if let Some(existing) = gap_groups[g].iter_mut().find(|grp| grp.source_id == a) {
                if lo < existing.x_min {
                    existing.x_min = lo;
                }
                if hi > existing.x_max {
                    existing.x_max = hi;
                }
            } else {
                gap_groups[g].push(GapBusGroup {
                    source_id: a,
                    x_min: lo,
                    x_max: hi,
                    track: 0,
                });
            }
        }
    }

    // Assign non-overlapping tracks per gap (greedy interval packing sorted by x_min).
    let mut gap_track_counts = vec![0usize; num_gaps];
    for g in 0..num_gaps {
        let groups = &mut gap_groups[g];
        sort_by_cmp(groups, |a, b| {
            a.x_min
                .total_cmp(&b.x_min)
                .then_with(|| a.x_max.total_cmp(&b.x_max))
                .then_with(|| a.source_id.cmp(&b.source_id))
        });
        let mut track_ends: Vec<f32> = Vec::new();
        for grp in groups.iter_mut() {
            let mut chosen = None;
            for (t_idx, end_x) in track_ends.iter_mut().enumerate() {
                if *end_x + 6.0 <= grp.x_min {
                    *end_x = grp.x_max;
                    chosen = Some(t_idx);
                    break;
                }
            }
            if let Some(t_idx) = chosen {
                grp.track = t_idx;
            } else {
                grp.track = track_ends.len();
                track_ends.push(grp.x_max);
            }
        }
        gap_track_counts[g] = track_ends.len();
    }

    let lookup_lane_y = |g: usize, source_id: usize| -> f32 {
        let gap_top = layer_y[g] + layer_height[g];
        let gap_bot = layer_y[g + 1];
        let lo_y = gap_top + CHANNEL_MARGIN;
        let hi_y = (gap_bot - CHANNEL_MARGIN).max(lo_y);
        let track_count = gap_track_counts[g];
        if track_count <= 1 {
            return (lo_y + hi_y) * 0.5;
        }
        let track = gap_groups[g]
            .iter()
            .find(|grp| grp.source_id == source_id)
            .map(|grp| grp.track)
            .unwrap_or(0);
        lo_y + (track as f32) * ((hi_y - lo_y) / (track_count - 1) as f32)
    };

    let mut result: Vec<Vec<(f32, f32)>> = vec![Vec::new(); edges.len()];

    for (ei, e) in edges.iter().enumerate() {
        if e.self_loop {
            let u = e.src.min(node_xy.len().saturating_sub(1));
            let (nx, ny) = node_xy[u];
            let w = lnodes[u].width;
            let h = lnodes[u].height;
            let cx = nx + w * 0.5;
            let rx = nx + w + 12.0;
            result[e.orig_idx] = vec![
                (cx, ny + h),
                (cx, ny + h + 10.0),
                (rx, ny + h + 10.0),
                (rx, ny - 10.0),
                (cx, ny - 10.0),
                (cx, ny),
            ];
            continue;
        }

        let chain = &edge_chains[ei];
        let mut pts: Vec<(f32, f32)> = Vec::with_capacity(chain.len() * 3);

        if !e.reversed {
            let src = chain[0];
            let dst = *chain.last().unwrap();
            let start_x = x_center[src];
            let start_y = node_xy[src].1 + lnodes[src].height;
            pts.push((start_x, start_y));

            for seg in chain.windows(2) {
                let a = seg[0];
                let b = seg[1];
                let xa = x_center[a];
                let xb = x_center[b];
                let g = lnodes[a].layer;
                let lane_y = lookup_lane_y(g, a);

                if (xa - xb).abs() > 0.5 {
                    pts.push((xa, lane_y));
                    pts.push((xb, lane_y));
                }
                if lnodes[b].is_dummy {
                    let mid_y = layer_y[lnodes[b].layer] + layer_height[lnodes[b].layer] * 0.5;
                    pts.push((xb, mid_y));
                }
            }

            let end_x = x_center[dst];
            let end_y = node_xy[dst].1;
            pts.push((end_x, end_y));
        } else {
            // Reversed edge: DAG went `dst_true (top) -> src_true (bottom)`,
            // so emit cleanly from true source bottom-center up to true target top-center.
            let true_src = *chain.last().unwrap();
            let true_dst = chain[0];
            let sx = x_center[true_src];
            let sy = node_xy[true_src].1 + lnodes[true_src].height;
            let dx = x_center[true_dst];
            let dy = node_xy[true_dst].1;

            // Step out below true_src, route vertically along side channel or intermediate dummies
            let rail_x = if chain.len() > 2 {
                x_center[chain[chain.len() - 2]]
            } else {
                (node_xy[true_src].0 + lnodes[true_src].width).max(node_xy[true_dst].0 + lnodes[true_dst].width) + 10.0
            };

            pts.push((sx, sy));
            pts.push((sx, sy + CHANNEL_MARGIN));
            pts.push((rail_x, sy + CHANNEL_MARGIN));

            for &id in chain[1..chain.len() - 1].iter().rev() {
                let mid_y = layer_y[lnodes[id].layer] + layer_height[lnodes[id].layer] * 0.5;
                pts.push((x_center[id], mid_y));
            }

            let top_lane_y = (dy - CHANNEL_MARGIN).max(4.0);
            let last_x = pts.last().map(|p| p.0).unwrap_or(rail_x);
            pts.push((last_x, top_lane_y));
            pts.push((dx, top_lane_y));
            pts.push((dx, dy));
        }

        result[e.orig_idx] = simplify_polyline(pts);
    }

    result
}

/// Remove near-duplicate points and redundant collinear intermediate points.
fn simplify_polyline(pts: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    let mut dedup: Vec<(f32, f32)> = Vec::with_capacity(pts.len());
    for p in pts {
        if let Some(&last) = dedup.last() {
            if (p.0 - last.0).abs() < 0.05 && (p.1 - last.1).abs() < 0.05 {
                continue;
            }
        }
        dedup.push(p);
    }
    if dedup.len() <= 2 {
        return dedup;
    }

    let mut clean: Vec<(f32, f32)> = Vec::with_capacity(dedup.len());
    clean.push(dedup[0]);
    for i in 1..dedup.len() - 1 {
        let a = *clean.last().unwrap();
        let b = dedup[i];
        let c = dedup[i + 1];
        let same_x = (a.0 - b.0).abs() < 0.05 && (b.0 - c.0).abs() < 0.05;
        let same_y = (a.1 - b.1).abs() < 0.05 && (b.1 - c.1).abs() < 0.05;
        if !same_x && !same_y {
            clean.push(b);
        }
    }
    clean.push(*dedup.last().unwrap());
    clean
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_box_overlaps(res: &LayoutResult, widths: &[f32], heights: &[f32]) {
        for i in 0..res.node_xy.len() {
            let (x1, y1) = res.node_xy[i];
            let (w1, h1) = (widths[i], heights[i]);
            assert!(x1.is_finite() && y1.is_finite(), "non-finite coords at {i}");
            assert!(x1 >= PADDING - 0.1 && y1 >= PADDING - 0.1, "box out of bounds at {i}");

            for j in (i + 1)..res.node_xy.len() {
                let (x2, y2) = res.node_xy[j];
                let (w2, h2) = (widths[j], heights[j]);
                let overlap_x = x1 < x2 + w2 - 0.05 && x2 < x1 + w1 - 0.05;
                let overlap_y = y1 < y2 + h2 - 0.05 && y2 < y1 + h1 - 0.05;
                assert!(
                    !(overlap_x && overlap_y),
                    "overlap between node {i} ({x1},{y1},{w1}x{h1}) and {j} ({x2},{y2},{w2}x{h2})"
                );
                // If on the same row, verify at least NODE_GAP separation
                if (y1 - y2).abs() < 0.1 {
                    let gap = if x1 < x2 { x2 - (x1 + w1) } else { x1 - (x2 + w2) };
                    assert!(
                        gap >= NODE_GAP - 0.1,
                        "insufficient horizontal gap ({gap}) between {i} and {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn diamond_layout_is_centered_and_non_overlapping() {
        // 0 (prophet) -> 1, 2 -> 3
        let widths = [96.0, 92.0, 92.0, 92.0];
        let heights = [56.0, 84.0, 84.0, 84.0];
        let flags = [1, 0, 0, 0];
        let src = [0, 0, 1, 2];
        let dst = [1, 2, 3, 3];
        let thick = [3.0, 2.0, 3.0, 2.0];

        let res = compute_layout(&widths, &heights, &flags, &src, &dst, &thick);
        assert_no_box_overlaps(&res, &widths, &heights);

        // Layer ordering: 0 at top, 1 & 2 on middle row, 3 at bottom
        assert!((res.node_xy[0].1 - PADDING).abs() < 0.01);
        assert!(res.node_xy[1].1 > res.node_xy[0].1);
        assert!((res.node_xy[1].1 - res.node_xy[2].1).abs() < 0.01);
        assert!(res.node_xy[3].1 > res.node_xy[1].1);

        // Prophet centered between children 1 and 2
        let c0 = res.node_xy[0].0 + widths[0] * 0.5;
        let c1 = res.node_xy[1].0 + widths[1] * 0.5;
        let c2 = res.node_xy[2].0 + widths[2] * 0.5;
        let c3 = res.node_xy[3].0 + widths[3] * 0.5;
        let mid = (c1 + c2) * 0.5;
        assert!((c0 - mid).abs() < 1.0, "prophet should center over children: c0={c0}, mid={mid}");
        assert!((c3 - mid).abs() < 1.0, "sink should center under parents: c3={c3}, mid={mid}");

        // Every edge has >= 2 waypoints
        assert_eq!(res.edge_points.len(), 4);
        for pts in &res.edge_points {
            assert!(pts.len() >= 2);
        }
    }

    #[test]
    fn long_multi_layer_edge_routes_around_intermediate_nodes() {
        // Spine: 0 -> 1 -> 2 -> 3 -> 4, plus long jump 0 -> 4
        let widths = [96.0, 92.0, 92.0, 92.0, 92.0];
        let heights = [56.0, 84.0, 84.0, 84.0, 84.0];
        let flags = [1, 0, 0, 0, 0];
        let src = [0, 1, 2, 3, 0];
        let dst = [1, 2, 3, 4, 4];
        let thick = [3.0, 3.0, 3.0, 3.0, 1.5];

        let res = compute_layout(&widths, &heights, &flags, &src, &dst, &thick);
        assert_no_box_overlaps(&res, &widths, &heights);

        // Long edge (index 4) should route cleanly outside intermediate boxes 1, 2, 3
        let long_pts = &res.edge_points[4];
        assert!(long_pts.len() >= 4, "long edge should bend around intermediate nodes: {long_pts:?}");
        for &(px, py) in long_pts {
            assert!(px.is_finite() && py.is_finite());
        }
        // Check intermediate dummy x does not fall strictly inside boxes 1, 2, 3 horizontally
        let rail_x = long_pts[2].0;
        for mid_node in 1..=3 {
            let (nx, _) = res.node_xy[mid_node];
            let inside = rail_x > nx + 0.5 && rail_x < nx + widths[mid_node] - 0.5;
            assert!(
                !inside,
                "long edge rail x={rail_x} intersects intermediate node {mid_node} [{nx}, {}]",
                nx + widths[mid_node]
            );
        }
    }

    #[test]
    fn cyclic_graph_does_not_panic_or_loop() {
        // 0 (prophet) -> 1 -> 2 -> 3 -> 1 (cycle), plus self-loop 2 -> 2
        let widths = [96.0, 92.0, 92.0, 92.0];
        let heights = [56.0, 84.0, 84.0, 84.0];
        let flags = [1, 0, 0, 0];
        let src = [0, 1, 2, 3, 2];
        let dst = [1, 2, 3, 1, 2];
        let thick = [2.0, 2.0, 2.0, 1.5, 1.0];

        let res = compute_layout(&widths, &heights, &flags, &src, &dst, &thick);
        assert_no_box_overlaps(&res, &widths, &heights);
        assert!((res.node_xy[0].1 - PADDING).abs() < 0.01);
        assert_eq!(res.edge_points.len(), 5);
        for (i, pts) in res.edge_points.iter().enumerate() {
            assert!(pts.len() >= 2, "edge {i} missing waypoints");
            for &(x, y) in pts {
                assert!(x.is_finite() && y.is_finite());
            }
        }
    }

    #[test]
    fn crossing_minimization_untangles_crossed_bipartite_layers() {
        // Top row: 0, 1; Bottom row initially crossed: 2 (from 1), 3 (from 0)
        let widths = [92.0; 4];
        let heights = [84.0; 4];
        let flags = [0; 4];
        let src = [0, 1];
        let dst = [3, 2];
        let thick = [2.0, 2.0];

        let res = compute_layout(&widths, &heights, &flags, &src, &dst, &thick);
        assert_no_box_overlaps(&res, &widths, &heights);

        // After crossing minimization, 0 and 3 should align on the same side, 1 and 2 on the other.
        let sign_top = res.node_xy[0].0 < res.node_xy[1].0;
        let sign_bot = res.node_xy[3].0 < res.node_xy[2].0;
        assert_eq!(sign_top, sign_bot, "bipartite crossing was not untangled");
    }

    #[test]
    fn abi_roundtrip_writes_and_frees_buffer() {
        let widths = [96.0_f32, 92.0];
        let heights = [56.0_f32, 84.0];
        let flags = [1_u32, 0];
        let src = [0_u32];
        let dst = [1_u32];
        let thick = [2.5_f32];

        let n = widths.len();
        let e = src.len();
        let in_bytes = 4 * (3 * n + 3 * e);
        let in_ptr = alloc(in_bytes);
        assert!(!in_ptr.is_null());

        unsafe {
            let base = in_ptr as *mut u32;
            std::ptr::copy_nonoverlapping(widths.as_ptr(), base as *mut f32, n);
            std::ptr::copy_nonoverlapping(heights.as_ptr(), base.add(n) as *mut f32, n);
            std::ptr::copy_nonoverlapping(flags.as_ptr(), base.add(2 * n), n);
            std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(3 * n), e);
            std::ptr::copy_nonoverlapping(dst.as_ptr(), base.add(3 * n + e), e);
            std::ptr::copy_nonoverlapping(thick.as_ptr(), base.add(3 * n + 2 * e) as *mut f32, e);

            let out_ptr = layout_dag(n, e, in_ptr);
            assert!(!out_ptr.is_null());
            let total_f32 = *out_ptr as usize;
            let out = std::slice::from_raw_parts(out_ptr, total_f32);
            assert!(out[1] > 100.0 && out[2] > 100.0);
            assert_eq!(out[3 + 2 * n] as usize, 2); // straight vertical edge has 2 points

            dealloc(out_ptr as *mut u8, total_f32 * 4);
            dealloc(in_ptr, in_bytes);
        }
    }
}
