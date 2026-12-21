import type { NextConfig } from "next";

const TRADITION_FILES = ["./data/traditions/**/*.json"];
const EN_DICT_FILE = "./data/en-dict.json.gz";

const nextConfig: NextConfig = {
  allowedDevOrigins: ["127.0.0.1", "localhost"],
  cacheComponents: true,
  partialPrefetching: true,
  // Pages read tradition packages and the English dictionary from disk; keep them in traced server output.
  outputFileTracingIncludes: {
    "/": [...TRADITION_FILES, EN_DICT_FILE],
    "/t/[id]": [...TRADITION_FILES, EN_DICT_FILE],
    "/api/en-dict": [EN_DICT_FILE],
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
