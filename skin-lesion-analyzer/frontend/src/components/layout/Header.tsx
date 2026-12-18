"use client";

import { useEffect, useState } from "react";
import { Menu, ScanSearch, X } from "lucide-react";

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
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  return (
    <header id="top" className="sticky top-0 z-50 bg-[#0B1F3A] text-white">
      <div className="mx-auto flex h-16 max-w-[1120px] items-center justify-between px-4 sm:px-6">
        <a
          href="#hero"
          className="inline-flex min-h-[44px] items-center gap-2.5 text-base font-semibold tracking-tight text-white"
        >
          <span
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[#0F9D9A]/50 bg-[#0F9D9A]/20 text-[#E6F6F5]"
            aria-hidden="true"
          >
            <ScanSearch className="h-4 w-4 text-[#0F9D9A]" />
          </span>
          <span>Skin Lesion AI Analyzer</span>
        </a>

        <nav aria-label="Primary navigation" className="hidden md:flex md:items-center md:gap-1">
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
          className="inline-flex h-11 w-11 items-center justify-center rounded-lg text-white transition-colors duration-150 hover:bg-[#14305A] md:hidden"
        >
          {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {menuOpen && (
        <nav
          id="mobile-navigation"
          aria-label="Mobile navigation"
          className="border-t border-white/10 bg-[#0B1F3A] px-4 py-3 md:hidden"
        >
          <div className="flex flex-col gap-1">
            {visibleNavItems.map((item) => {
              const isActive = activeId === item.id;
              return (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  onClick={() => setMenuOpen(false)}
                  className={`flex min-h-[44px] items-center rounded-lg border-l-2 px-3 text-sm font-medium transition-colors duration-150 ${
                    isActive
                      ? "border-[#0F9D9A] bg-[#14305A] text-white"
                      : "border-transparent text-slate-200 hover:bg-[#14305A]"
                  }`}
                >
                  {item.label}
                </a>
              );
            })}
          </div>
        </nav>
      )}
    </header>
  );
}
