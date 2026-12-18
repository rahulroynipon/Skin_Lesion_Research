"use client";

import { useEffect, useState } from "react";
import { Menu, X } from "lucide-react";

const NAV_ITEMS = [
  { id: "upload", label: "Upload" },
  { id: "results", label: "Results" },
  { id: "methodology", label: "Methodology" },
  { id: "performance", label: "Performance" },
  { id: "team", label: "Team" },
  { id: "disclaimer", label: "Disclaimer" },
] as const;

export function Header({ showResults = false }: { showResults?: boolean }) {
  const [activeId, setActiveId] = useState<string>("upload");
  const [menuOpen, setMenuOpen] = useState(false);

  const visibleNavItems = showResults
    ? NAV_ITEMS
    : NAV_ITEMS.filter((item) => item.id !== "results");

  useEffect(() => {
    const items = showResults
      ? NAV_ITEMS
      : NAV_ITEMS.filter((item) => item.id !== "results");
    const sections = items
      .map((item) => document.getElementById(item.id))
      .filter((el): el is HTMLElement => el !== null);

    if (sections.length === 0) return;

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
        if (visible.length > 0 && visible[0].target.id) {
          setActiveId(visible[0].target.id);
        }
      },
      { rootMargin: "-96px 0px -55% 0px", threshold: 0.01 }
    );

    sections.forEach((sec) => observer.observe(sec));
    return () => observer.disconnect();
  }, [showResults]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMenuOpen(false);
      }
    };
    const handleResize = () => {
      if (window.innerWidth >= 768) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("resize", handleResize);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("resize", handleResize);
    };
  }, []);

  return (
    <header id="top" className="sticky top-0 z-50 bg-[#0B1F3A] text-white">
      <div className="mx-auto flex h-16 max-w-[1120px] items-center justify-between gap-2 px-4 sm:px-6">
        <a
          href="#hero"
          onClick={() => setMenuOpen(false)}
          className="inline-flex min-h-[44px] min-w-0 items-center gap-2.5 text-[15px] font-semibold tracking-tight text-white sm:gap-3 sm:text-base"
        >
          <span
            className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#0F9D9A] text-white"
            aria-hidden="true"
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="h-4.5 w-4.5"
            >
              <path d="M4 8V6a2 2 0 0 1 2-2h2" />
              <path d="M4 16v2a2 2 0 0 0 2 2h2" />
              <path d="M16 4h2a2 2 0 0 1 2 2v2" />
              <path d="M16 20h2a2 2 0 0 0 2-2v-2" />
              <circle cx="12" cy="12" r="4" />
              <circle cx="12" cy="12" r="1.25" fill="currentColor" stroke="none" />
            </svg>
          </span>
          <span className="truncate">Skin Lesion AI Analyzer</span>
        </a>

        <nav
          aria-label="Primary navigation"
          className="hidden md:flex md:items-center md:gap-1"
        >
          {visibleNavItems.map((item) => {
            const isActive = activeId === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={`inline-flex min-h-[44px] items-center border-b-2 px-3 text-sm font-medium transition-colors duration-150 ${
                  isActive
                    ? "border-[#0F9D9A] text-white"
                    : "border-transparent text-slate-300 hover:text-white"
                }`}
              >
                {item.label}
              </a>
            );
          })}
        </nav>

        <button
          type="button"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-expanded={menuOpen}
          aria-controls="mobile-navigation"
          aria-label={menuOpen ? "Close navigation menu" : "Open navigation menu"}
          className="inline-flex h-11 w-11 shrink-0 items-center justify-center rounded-lg border border-white/15 bg-[#14305A]/60 text-white transition-colors duration-150 hover:bg-[#14305A] md:hidden"
        >
          {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {menuOpen && (
        <nav
          id="mobile-navigation"
          aria-label="Mobile navigation"
          className="border-t border-white/15 bg-[#0B1F3A] px-4 pb-4 pt-2 shadow-lg md:hidden"
        >
          <div className="flex flex-col gap-1">
            {visibleNavItems.map((item) => {
              const isActive = activeId === item.id;
              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  onClick={() => setMenuOpen(false)}
                  className={`flex min-h-[44px] items-center justify-between rounded-lg border-l-2 px-3.5 text-sm font-medium transition-colors duration-150 ${
                    isActive
                      ? "border-[#0F9D9A] bg-[#14305A] text-white"
                      : "border-transparent text-slate-200 hover:bg-[#14305A]/70 hover:text-white"
                  }`}
                >
                  <span>{item.label}</span>
                  {isActive && (
                    <span
                      className="h-1.5 w-1.5 rounded-full bg-[#0F9D9A]"
                      aria-hidden="true"
                    />
                  )}
                </a>
              );
            })}
          </div>
          <p className="mt-3 border-t border-white/10 px-3.5 pt-2.5 text-[12px] text-slate-400">
            City University · Department of CSE
          </p>
        </nav>
      )}
    </header>
  );
}
