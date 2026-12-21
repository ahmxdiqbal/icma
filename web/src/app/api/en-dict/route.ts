import { NextResponse } from "next/server";
import { getEnDictGzipBytes } from "@/lib/en-dict.server";

export async function GET(): Promise<NextResponse> {
  const gz = getEnDictGzipBytes();
  if (gz === null) {
    return NextResponse.json(
      { narrators: {}, books: {}, booksByAr: {} },
      {
        headers: {
          "Cache-Control": "public, max-age=60",
        },
      },
    );
  }
  return new NextResponse(new Uint8Array(gz), {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Content-Encoding": "gzip",
      "Cache-Control": "public, max-age=3600, stale-while-revalidate=86400",
    },
  });
}
