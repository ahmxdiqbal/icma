"use client";

import type { ReactElement } from "react";
import { useLanguage } from "@/components/language-provider";

export function TraditionHeading({
  titleEn,
  titleAr,
  fallbackId,
}: {
  titleEn: string;
  titleAr: string;
  fallbackId: string;
}): ReactElement {
  const { lang } = useLanguage();
  const showAr = lang === "ar" ? Boolean(titleAr) : !titleEn && Boolean(titleAr);
  if (showAr) {
    return (
      <h1 dir="rtl" lang="ar" className="mt-1 font-arabic text-[28px] font-bold leading-relaxed sm:text-[32px]">
        {titleAr}
      </h1>
    );
  }
  return (
    <h1 className="mt-1 text-[30px] font-bold leading-tight sm:text-[36px]">
      {titleEn || titleAr || fallbackId}
    </h1>
  );
}
