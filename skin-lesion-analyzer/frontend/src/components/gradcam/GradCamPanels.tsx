import { AlertCircle } from "lucide-react";
import { GRADCAM_EXPLANATION } from "@/lib/constants";
import { GradCAMResponse } from "@/types/api";

interface GradCamPanelsProps {
  gradcam: GradCAMResponse | null;
  error: string | null;
}

export function GradCamPanels({ gradcam, error }: GradCamPanelsProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="mb-4 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
        <h3 className="text-lg font-semibold text-slate-900">
          Grad-CAM Spatial Attribution
        </h3>
        {gradcam && (
          <span className="font-mono text-xs text-slate-500">
            Target layer: {gradcam.target_layer}
          </span>
        )}
      </div>

      {error && !gradcam && (
        <div className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3.5 text-sm text-amber-800">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {gradcam && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            {[
              { title: "Original Image (224×224)", src: gradcam.original_image },
              { title: "Grad-CAM Heatmap", src: gradcam.gradcam_heatmap },
              { title: "Grad-CAM Overlay", src: gradcam.gradcam_overlay },
            ].map((panel) => (
              <div
                key={panel.title}
                className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50"
              >
                <div className="aspect-square w-full bg-white p-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={panel.src}
                    alt={panel.title}
                    className="h-full w-full rounded object-contain"
                  />
                </div>
                <div className="border-t border-slate-200 px-3 py-2 text-center text-xs font-semibold text-slate-700">
                  {panel.title}
                </div>
              </div>
            ))}
          </div>

          <p className="mt-4 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-xs leading-relaxed text-slate-600">
            {gradcam.explanation || GRADCAM_EXPLANATION}
          </p>
        </>
      )}
    </div>
  );
}
