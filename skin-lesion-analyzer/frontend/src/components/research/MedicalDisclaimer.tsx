import { AlertTriangle } from "lucide-react";
import { MEDICAL_DISCLAIMER } from "@/lib/constants";

export function MedicalDisclaimer() {
  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-950">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
        <div>
          <p className="font-semibold">Research &amp; Medical Disclaimer</p>
          <p className="mt-1 leading-relaxed text-amber-900">
            {MEDICAL_DISCLAIMER}
          </p>
        </div>
      </div>
    </div>
  );
}
