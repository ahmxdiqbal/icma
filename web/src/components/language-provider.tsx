"use client";

import {
  createContext,
  useContext,
  useMemo,
  useSyncExternalStore,
  type ReactElement,
  type ReactNode,
} from "react";
import type { UiLang } from "@/lib/i18n";

const STORAGE_KEY = "icma_lang";
const LANG_EVENT = "icma-lang-change";

function parseLang(raw: string | null): UiLang {
  return raw === "ar" ? "ar" : "en";
}

export function readStoredLang(): UiLang {
  if (typeof window === "undefined") return "en";
  try {
    return parseLang(window.localStorage.getItem(STORAGE_KEY));
  } catch {
    return "en";
  }
}

function getServerLang(): UiLang {
  return "en";
}

export function subscribeLang(onStoreChange: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onStorage = (e: StorageEvent): void => {
    if (e.key === null || e.key === STORAGE_KEY) onStoreChange();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(LANG_EVENT, onStoreChange);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(LANG_EVENT, onStoreChange);
  };
}

export function writeStoredLang(next: UiLang): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Ignore storage quota or restricted-mode errors.
  }
  window.dispatchEvent(new Event(LANG_EVENT));
}

export interface LanguageContextValue {
  lang: UiLang;
  setLang: (lang: UiLang) => void;
}

const LanguageContext = createContext<LanguageContextValue>({
  lang: "en",
  setLang: writeStoredLang,
});

export function LanguageProvider({ children }: { children: ReactNode }): ReactElement {
  const lang = useSyncExternalStore(subscribeLang, readStoredLang, getServerLang);
  const value = useMemo<LanguageContextValue>(() => ({ lang, setLang: writeStoredLang }), [lang]);
  return <LanguageContext value={value}>{children}</LanguageContext>;
}

export function useLanguage(): LanguageContextValue {
  return useContext(LanguageContext);
}

export function LanguageToggle(): ReactElement {
  const { lang, setLang } = useLanguage();
  return (
    <div
      role="group"
      aria-label="Language"
      className="ms-auto inline-flex shrink-0 items-center rounded-md border border-rule bg-paper-raised p-0.5 text-[13.5px]"
    >
      <button
        type="button"
        aria-pressed={lang === "en"}
        onClick={() => setLang("en")}
        className={`rounded px-2.5 py-0.5 transition-colors ${
          lang === "en" ? "bg-lapis font-semibold text-lapis-ink" : "text-ink-muted hover:text-ink"
        }`}
      >
        English
      </button>
      <button
        type="button"
        lang="ar"
        aria-pressed={lang === "ar"}
        onClick={() => setLang("ar")}
        className={`rounded px-2.5 py-0.5 font-arabic text-[15px] leading-tight transition-colors ${
          lang === "ar" ? "bg-lapis font-semibold text-lapis-ink" : "text-ink-muted hover:text-ink"
        }`}
      >
        العربية
      </button>
    </div>
  );
}
