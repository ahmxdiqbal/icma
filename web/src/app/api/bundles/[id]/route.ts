import type { NextRequest } from "next/server";
import { loadBundleGzipBytes } from "@/lib/bundle-store";

export async function GET(
  _request: NextRequest,
  context: { params: Promise<{ id: string }> },
): Promise<Response> {
  const { id } = await context.params;
  const gz = await loadBundleGzipBytes(id);
  if (gz === null) {
    return new Response("Not found", { status: 404 });
  }
  return new Response(new Uint8Array(gz), {
    status: 200,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Content-Encoding": "gzip",
      "Cache-Control": "public, max-age=3600, s-maxage=86400, stale-while-revalidate=604800",
    },
  });
}
