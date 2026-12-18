"use client";

import { ArrowUp } from "lucide-react";
import { INSTITUTION_INFO } from "@/lib/constants";

const FOOTER_LINKS = [
  { href: "#upload", label: "Upload" },
  { href: "#results", label: "Results" },
  { href: "#methodology", label: "Methodology" },
  { href: "#performance", label: "Performance" },
  { href: "#team", label: "Team" },
  { href: "#disclaimer", label: "Disclaimer" },
] as const;

export function Footer({ showResults = false }: { showResults?: boolean }) {
  const visibleLinks = showResults
    ? FOOTER_LINKS
    : FOOTER_LINKS.filter((link) => link.href !== "#results");

  return (
    <footer id="footer" className="bg-[#0B1F3A] py-12 text-white">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="grid grid-cols-1 gap-8 md:grid-cols-12 md:items-start">
          {/* University & Research Identity */}
          <div className="space-y-3 md:col-span-6">
            <div className="inline-flex items-center rounded-lg bg-white px-3 py-1.5">
              {/* eslint-disable-next-line @next/next/img-element */}
              <img
                src="/images/city-university-logo.png"
                alt="City University official logo"
                className="h-9 w-auto object-contain"
              />
            </div>

            <div className="space-y-1">
              <p className="text-base font-semibold text-white">
                {INSTITUTION_INFO.university}, {INSTITUTION_INFO.city}
              </p>
              <p className="text-sm leading-[22px] text-slate-300">
                {INSTITUTION_INFO.department}
              </p>
              <p className="text-sm leading-[22px] text-slate-300">
                Academic research prototype
              </p>
            </div>
          </div>

          {/* Section Anchors */}
          <div className="md:col-span-4">
            <p className="text-[12px] font-semibold uppercase tracking-wider text-slate-400">
              Sections
            </p>
            <nav
              aria-label="Footer navigation"
              className="mt-3 grid grid-cols-2 gap-x-6 gap-y-2 text-sm"
            >
              {visibleLinks.map((link) => (
                <a
                  key={link.href}
                  href={link.href}
                  className="text-slate-300 transition-colors duration-150 hover:text-white"
                >
                  {link.label}
                </a>
              ))}
            </nav>
          </div>

          {/* Back to Top */}
          <div className="md:col-span-2 md:flex md:justify-end">
            <a
              href="#hero"
              onClick={(e) => {
                e.preventDefault();
                window.scrollTo({ top: 0, behavior: "smooth" });
              }}
              className="inline-flex h-11 items-center gap-2 rounded-lg border border-white/20 bg-white/5 px-4 text-sm font-medium text-[#E6F6F5] transition-colors duration-150 hover:border-[#0F9D9A] hover:bg-white/10 hover:text-white"
            >
              <ArrowUp className="h-4 w-4 text-[#0F9D9A]" />
              Back to top
            </a>
          </div>
        </div>

        <div className="mt-10 flex flex-col justify-between gap-2 border-t border-white/15 pt-6 text-[13px] text-slate-300 sm:flex-row sm:items-center">
          <p>© 2026 Skin Lesion AI Analyzer · {INSTITUTION_INFO.university}</p>
          <p className="text-slate-400">
            EfficientNet-B0 (EXP-03) · Academic Research Demonstration
          </p>
        </div>
      </div>
    </footer>
  );
}
