import { INSTITUTION_INFO } from "@/lib/constants";

const FOOTER_LINKS = [
  { href: "#upload", label: "Upload" },
  { href: "#results", label: "Results" },
  { href: "#methodology", label: "Methodology" },
  { href: "#performance", label: "Performance" },
  { href: "#team", label: "Team" },
  { href: "#disclaimer", label: "Disclaimer" },
] as const;

export function Footer() {
  return (
    <footer id="footer" className="bg-[#0B1F3A] py-12 text-white">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-start">
          <div className="space-y-1.5">
            <p className="text-base font-semibold text-white">
              {INSTITUTION_INFO.university}, {INSTITUTION_INFO.city}
            </p>
            <p className="text-sm text-slate-300">
              {INSTITUTION_INFO.department} · Academic research prototype
            </p>
            <p className="text-sm text-slate-300">
              Research supervisor: {INSTITUTION_INFO.supervisor.name}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
            {FOOTER_LINKS.map((link) => (
              <a
                key={link.href}
                href={link.href}
                className="text-slate-300 transition-colors duration-150 hover:text-white"
              >
                {link.label}
              </a>
            ))}
            <a
              href="#top"
              className="font-medium text-[#E6F6F5] underline decoration-[#0F9D9A] underline-offset-4 hover:text-white"
            >
              Back to top
            </a>
          </div>
        </div>

        <div className="mt-8 border-t border-white/15 pt-6 text-[13px] text-slate-300">
          © 2026 Skin Lesion AI Analyzer · {INSTITUTION_INFO.university}
        </div>
      </div>
    </footer>
  );
}
