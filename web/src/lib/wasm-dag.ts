/**
 * Rust -> WebAssembly Sugiyama layered DAG layout runner.
 *
 * - Browser: lazily spawns a single persistent inline-Blob Web Worker so layout runs off the
 *   main UI thread (automatically falling back to main-thread Wasm if Worker creation is blocked
 *   by CSP).
 * - Node / Vitest / SSR: instantiates the exact same embedded Wasm module directly via
 *   `WebAssembly.instantiate` on first call.
 */
import type { CleanBundle, CleanEdge, CleanNode, HorizontalLayout, PositionedBox } from "./bundle-views";
import { WASM_DAG_BASE64 } from "./wasm-dag-binary";

interface WasmDagExports {
  memory: WebAssembly.Memory;
  alloc: (bytes: number) => number;
  dealloc: (ptr: number, bytes: number) => void;
  layout_dag: (nodeCount: number, edgeCount: number, inputPtr: number) => number;
}

interface WorkerRequest {
  id: number;
  nodeCount: number;
  edgeCount: number;
  inputBuffer: ArrayBuffer;
}

interface WorkerSuccessResponse {
  id: number;
  ok: true;
  resultBuffer: ArrayBuffer;
}

interface WorkerErrorResponse {
  id: number;
  ok: false;
  error: string;
}

type WorkerResponse = WorkerSuccessResponse | WorkerErrorResponse;

interface PendingJob {
  nodeCount: number;
  edgeCount: number;
  inputBuffer: ArrayBuffer;
  resolve: (result: Float32Array) => void;
  reject: (err: Error) => void;
}

function defaultNodeSize(node: CleanNode): { width: number; height: number } {
  if (node.kind === "prophet") return { width: 96, height: 56 };
  if (node.kind === "gap" || node.kind === "collapsed_chain" || node.kind === "collapsed_leaves") {
    return { width: 92, height: 48 };
  }
  return { width: 92, height: 84 };
}

function decodeBase64(b64: string): Uint8Array<ArrayBuffer> {
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

// ---------------------------------------------------------------------------
// Direct (Node / Vitest / fallback) Wasm instantiation
// ---------------------------------------------------------------------------

let directInstancePromise: Promise<WasmDagExports> | null = null;

function getDirectWasm(): Promise<WasmDagExports> {
  if (directInstancePromise === null) {
    const bytes = decodeBase64(WASM_DAG_BASE64);
    directInstancePromise = WebAssembly.instantiate(bytes).then((res) => {
      return res.instance.exports as unknown as WasmDagExports;
    });
  }
  return directInstancePromise;
}

async function runDirectWasm(
  nodeCount: number,
  edgeCount: number,
  inputBuffer: ArrayBuffer,
): Promise<Float32Array> {
  const wasm = await getDirectWasm();
  const inputBytes = new Uint8Array(inputBuffer);
  const inPtr = wasm.alloc(inputBytes.byteLength);
  if (inPtr === 0) {
    throw new Error("wasm-dag: alloc failed");
  }
  let outPtr = 0;
  let outByteLength = 0;
  try {
    new Uint8Array(wasm.memory.buffer, inPtr, inputBytes.byteLength).set(inputBytes);
    outPtr = wasm.layout_dag(nodeCount, edgeCount, inPtr);
    if (outPtr === 0) {
      throw new Error("wasm-dag: layout_dag returned null");
    }
    const header = new Float32Array(wasm.memory.buffer, outPtr, 1);
    const totalF32 = Math.trunc(header[0] ?? 0);
    outByteLength = totalF32 * 4;
    const view = new Float32Array(wasm.memory.buffer, outPtr, totalF32);
    const copy = new Float32Array(totalF32);
    copy.set(view);
    return copy;
  } finally {
    if (outPtr !== 0 && outByteLength > 0) {
      wasm.dealloc(outPtr, outByteLength);
    }
    wasm.dealloc(inPtr, inputBytes.byteLength);
  }
}

// ---------------------------------------------------------------------------
// Browser persistent inline-Blob Web Worker
// ---------------------------------------------------------------------------

let workerInstance: Worker | null = null;
let workerDisabled = false;
let nextRequestId = 1;
const pendingJobs = new Map<number, PendingJob>();

function buildWorkerSource(): string {
  return `
const WASM_BASE64 = ${JSON.stringify(WASM_DAG_BASE64)};
let instancePromise = null;

function decodeBase64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

function getInstance() {
  if (instancePromise === null) {
    const bytes = decodeBase64(WASM_BASE64);
    instancePromise = WebAssembly.instantiate(bytes).then((res) => res.instance.exports);
  }
  return instancePromise;
}

self.onmessage = async (event) => {
  const { id, nodeCount, edgeCount, inputBuffer } = event.data;
  try {
    const wasm = await getInstance();
    const inputBytes = new Uint8Array(inputBuffer);
    const inPtr = wasm.alloc(inputBytes.byteLength);
    if (inPtr === 0) throw new Error("wasm-dag: alloc failed");
    let outPtr = 0;
    let outByteLength = 0;
    try {
      new Uint8Array(wasm.memory.buffer, inPtr, inputBytes.byteLength).set(inputBytes);
      outPtr = wasm.layout_dag(nodeCount, edgeCount, inPtr);
      if (outPtr === 0) throw new Error("wasm-dag: layout_dag returned null");
      const header = new Float32Array(wasm.memory.buffer, outPtr, 1);
      const totalF32 = header[0] | 0;
      outByteLength = totalF32 * 4;
      const view = new Float32Array(wasm.memory.buffer, outPtr, totalF32);
      const copy = new Float32Array(totalF32);
      copy.set(view);
      self.postMessage({ id, ok: true, resultBuffer: copy.buffer }, [copy.buffer]);
    } finally {
      if (outPtr !== 0 && outByteLength > 0) wasm.dealloc(outPtr, outByteLength);
      wasm.dealloc(inPtr, inputBytes.byteLength);
    }
  } catch (err) {
    self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
  }
};
`;
}

function fallbackAllPendingToDirect(): void {
  const jobs = [...pendingJobs.values()];
  pendingJobs.clear();
  for (const job of jobs) {
    runDirectWasm(job.nodeCount, job.edgeCount, job.inputBuffer).then(job.resolve, job.reject);
  }
}

function getWorker(): Worker | null {
  if (workerDisabled) return null;
  if (typeof window === "undefined" || typeof Worker === "undefined" || typeof Blob === "undefined") {
    return null;
  }
  if (workerInstance !== null) return workerInstance;

  try {
    const blob = new Blob([buildWorkerSource()], { type: "text/javascript" });
    const url = URL.createObjectURL(blob);
    const worker = new Worker(url);
    URL.revokeObjectURL(url);

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const job = pendingJobs.get(msg.id);
      if (job === undefined) return;
      pendingJobs.delete(msg.id);
      if (msg.ok) {
        job.resolve(new Float32Array(msg.resultBuffer));
      } else {
        job.reject(new Error(msg.error));
      }
    };

    worker.onerror = () => {
      workerDisabled = true;
      worker.terminate();
      workerInstance = null;
      fallbackAllPendingToDirect();
    };

    workerInstance = worker;
    return worker;
  } catch {
    workerDisabled = true;
    return null;
  }
}

function runWasm(nodeCount: number, edgeCount: number, inputBuffer: ArrayBuffer): Promise<Float32Array> {
  const worker = getWorker();
  if (worker === null) {
    return runDirectWasm(nodeCount, edgeCount, inputBuffer);
  }

  return new Promise<Float32Array>((resolve, reject) => {
    const id = nextRequestId++;
    pendingJobs.set(id, { nodeCount, edgeCount, inputBuffer, resolve, reject });
    const req: WorkerRequest = { id, nodeCount, edgeCount, inputBuffer };
    try {
      worker.postMessage(req);
    } catch {
      pendingJobs.delete(id);
      workerDisabled = true;
      worker.terminate();
      workerInstance = null;
      runDirectWasm(nodeCount, edgeCount, inputBuffer).then(resolve, reject);
    }
  });
}

// ---------------------------------------------------------------------------
// Public API: CleanBundle -> HorizontalLayout
// ---------------------------------------------------------------------------

/**
 * Lay out a `CleanBundle` vertically Top->Bottom using the Rust/Wasm Sugiyama engine
 * (off the main thread in a Web Worker in browsers, or direct Wasm in Node/Vitest).
 */
export async function layoutDagWasm(
  bundle: CleanBundle,
  sizeOf: (node: CleanNode) => { width: number; height: number } = defaultNodeSize,
): Promise<HorizontalLayout> {
  const nodeCount = bundle.nodes.length;
  if (nodeCount === 0) {
    return { width: 0, height: 0, nodes: {}, edges: {} };
  }

  const indexByKey = new Map<string, number>();
  const widths = new Float32Array(nodeCount);
  const heights = new Float32Array(nodeCount);
  const flags = new Uint32Array(nodeCount);

  for (let i = 0; i < nodeCount; i++) {
    const node = bundle.nodes[i];
    if (node === undefined) continue;
    indexByKey.set(node.key, i);
    const sz = sizeOf(node);
    widths[i] = sz.width;
    heights[i] = sz.height;
    flags[i] = node.kind === "prophet" ? 1 : 0;
  }

  const validEdges: CleanEdge[] = [];
  const srcList: number[] = [];
  const dstList: number[] = [];
  for (const edge of bundle.edges) {
    const s = indexByKey.get(edge.source);
    const d = indexByKey.get(edge.target);
    if (s === undefined || d === undefined) continue;
    validEdges.push(edge);
    srcList.push(s);
    dstList.push(d);
  }
  const edgeCount = validEdges.length;

  // Pack all 6 typed arrays into one 4-byte-aligned ArrayBuffer.
  const totalWords = 3 * nodeCount + 3 * edgeCount;
  const inputBuffer = new ArrayBuffer(totalWords * 4);
  new Float32Array(inputBuffer, 0, nodeCount).set(widths);
  new Float32Array(inputBuffer, nodeCount * 4, nodeCount).set(heights);
  new Uint32Array(inputBuffer, 2 * nodeCount * 4, nodeCount).set(flags);

  const edgeSrcView = new Uint32Array(inputBuffer, 3 * nodeCount * 4, edgeCount);
  const edgeDstView = new Uint32Array(inputBuffer, (3 * nodeCount + edgeCount) * 4, edgeCount);
  const edgeThickView = new Float32Array(inputBuffer, (3 * nodeCount + 2 * edgeCount) * 4, edgeCount);
  for (let i = 0; i < edgeCount; i++) {
    edgeSrcView[i] = srcList[i] ?? 0;
    edgeDstView[i] = dstList[i] ?? 0;
    edgeThickView[i] = validEdges[i]?.width ?? 1.5;
  }

  const out = await runWasm(nodeCount, edgeCount, inputBuffer);

  const width = out[1] ?? 0;
  const height = out[2] ?? 0;

  const nodes: Record<string, PositionedBox> = {};
  let cursor = 3;
  for (let i = 0; i < nodeCount; i++) {
    const node = bundle.nodes[i];
    if (node !== undefined) {
      nodes[node.key] = {
        x: out[cursor] ?? 0,
        y: out[cursor + 1] ?? 0,
        width: widths[i] ?? 0,
        height: heights[i] ?? 0,
      };
    }
    cursor += 2;
  }

  const ptCounts = new Int32Array(edgeCount);
  for (let i = 0; i < edgeCount; i++) {
    ptCounts[i] = Math.trunc(out[cursor + i] ?? 0);
  }
  cursor += edgeCount;

  const edges: Record<string, Array<{ x: number; y: number }>> = {};
  for (let i = 0; i < edgeCount; i++) {
    const edge = validEdges[i];
    const count = ptCounts[i] ?? 0;
    const pts: Array<{ x: number; y: number }> = [];
    for (let p = 0; p < count; p++) {
      pts.push({
        x: out[cursor] ?? 0,
        y: out[cursor + 1] ?? 0,
      });
      cursor += 2;
    }
    if (edge !== undefined) {
      edges[edge.id] = pts;
    }
  }

  return { width, height, nodes, edges };
}
