import { AlertTriangle } from "lucide-react";
import { MEDICAL_DISCLAIMER } from "@/lib/constants";

export function MedicalDisclaimer() {
  return (
    <section id="disclaimer" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div
          role="note"
          aria-label="Academic Research Disclaimer"
          className="rounded-xl border border-amber-300 border-l-4 border-l-[#B45309] bg-[#FEF3C7] p-6 text-[#B45309]"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#B45309]" />
            <div>
              <h2 className="text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
                Academic Research Disclaimer
              </h2>
              <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#1E293B]">
                {MEDICAL_DISCLAIMER}
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
