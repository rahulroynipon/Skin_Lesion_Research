import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { MEDICAL_DISCLAIMER } from "@/lib/constants";

const KEY_LIMITATIONS = [
  "University research prototype for academic evaluation only.",
  "Outputs are research predictions, not a medical diagnosis.",
  "Do not use for clinical decisions or patient triage.",
  "Consult a qualified dermatologist for any skin concern.",
] as const;

export function MedicalDisclaimer() {
  return (
    <section id="disclaimer" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div
          role="note"
          aria-label="Academic Research Disclaimer"
          className="overflow-hidden rounded-xl border border-[#FDE68A] border-l-4 border-l-[#B45309] bg-[#FEF3C7]"
        >
          <div className="grid grid-cols-1 gap-4 p-4 sm:gap-6 sm:p-8 lg:grid-cols-12 lg:items-center">
            <div className="lg:col-span-7">
              <div className="flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center sm:gap-3">
                <div className="flex items-center justify-between gap-2 sm:justify-start">
                  <span className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-amber-200/70 text-[#B45309] sm:h-9 sm:w-9">
                    <AlertTriangle className="h-4 w-4 sm:h-5 sm:w-5" />
                  </span>
                  <span className="rounded-full border border-amber-300 bg-white/75 px-2.5 py-0.5 text-[12px] font-medium text-[#B45309] sm:hidden">
                    Research Use Only
                  </span>
                </div>

                <h2 className="text-[18px] font-semibold leading-[26px] text-[#0B1F3A] sm:text-[20px] sm:leading-[28px]">
                  Academic Research Disclaimer
                </h2>

                <span className="hidden rounded-full border border-amber-300 bg-white/75 px-2.5 py-0.5 text-[12px] font-medium text-[#B45309] sm:inline-block">
                  Research Use Only
                </span>
              </div>

              <p className="mt-2.5 max-w-[68ch] text-[15px] leading-[24px] text-[#1E293B] sm:mt-3 sm:text-base sm:leading-[26px]">
                {MEDICAL_DISCLAIMER}
              </p>
            </div>

            <div className="rounded-lg border border-amber-200/80 bg-white/70 p-3.5 sm:p-4 lg:col-span-5">
              <p className="text-[12px] font-semibold uppercase tracking-wider text-[#B45309]">
                Scope &amp; Safety Notice
              </p>
              <ul className="mt-2.5 space-y-2">
                {KEY_LIMITATIONS.map((item) => (
                  <li
                    key={item}
                    className="flex items-start gap-2 text-[13px] leading-[19px] text-[#1E293B]"
                  >
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#B45309]" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
