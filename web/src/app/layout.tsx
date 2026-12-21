import type { Metadata } from "next";
import { Alegreya_Sans, Amiri } from "next/font/google";
import Link from "next/link";
import { Suspense } from "react";
import { BundleSidebar } from "@/components/bundle-sidebar";
import { LanguageProvider, LanguageToggle } from "@/components/language-provider";
import { listTraditionSummaries } from "@/lib/view";
import "./globals.css";

const alegreyaSans = Alegreya_Sans({
  variable: "--font-alegreya-sans",
  subsets: ["latin"],
  weight: ["400", "500", "700"],
  style: ["normal", "italic"],
});

const amiri = Amiri({
  variable: "--font-amiri",
  subsets: ["arabic"],
  weight: ["400", "700"],
});

export const metadata: Metadata = {
  title: { default: "Isnad bundles", template: "%s · Isnad bundles" },
  description: "Hadith chains across collections merged into interactive bundles with extracted matns.",
};

async function SidebarLoader(): Promise<React.ReactElement> {
  const { items, total } = await listTraditionSummaries(50);
  return <BundleSidebar initialBundles={items} totalCount={total} />;
}

export default function RootLayout({ children }: LayoutProps<"/">): React.ReactElement {
  return (
    <html lang="en" className={`${alegreyaSans.variable} ${amiri.variable} antialiased`}>
      <body className="flex min-h-dvh flex-col font-sans text-[16px] leading-normal">
        <LanguageProvider>
          <header className="border-b border-rule">
            <div className="flex items-center gap-3 px-4 py-3 sm:px-6">
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
                <Link href="/" className="text-[17px] font-bold tracking-tight text-ink hover:text-lapis">
                  Isnad bundles
                </Link>
                <span className="text-sm text-ink-muted">for isnad-cum-matn analysis</span>
              </div>
              <LanguageToggle />
            </div>
          </header>
          <div className="flex flex-1 flex-col lg:flex-row">
            <Suspense
              fallback={
                <aside className="w-full shrink-0 border-b border-rule px-4 py-3 text-[14px] text-ink-muted lg:w-72 lg:border-e lg:border-b-0">
                  Loading bundles…
                </aside>
              }
            >
              <SidebarLoader />
            </Suspense>
            <div className="flex min-w-0 flex-1 flex-col">{children}</div>
          </div>
        </LanguageProvider>
      </body>
    </html>
  );
}
