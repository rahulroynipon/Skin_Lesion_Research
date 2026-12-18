"use client";

import { Eye, Loader2, RotateCcw } from "lucide-react";
import { BatchPredictionResponse } from "@/types/api";

interface BatchComparisonResultsProps {
  batchResult: BatchPredictionResponse;
  loadingGradcamIndex: number | null;
  onInspectGradcam: (index: number) => void;
  onReset: () => void;
}

export function BatchComparisonResults({
  batchResult,
  loadingGradcamIndex,
  onInspectGradcam,
  onReset,
}: BatchComparisonResultsProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Multi-Image Comparison Results
          </h2>
          <p className="text-sm text-slate-600">
            Analyzed {batchResult.succeeded} of {batchResult.total_images} images in{" "}
            {batchResult.total_processing_time_ms.toFixed(1)} ms ({batchResult.model_info.device.toUpperCase()})
          </p>
        </div>
        <button
          type="button"
          onClick={onReset}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 transition hover:bg-slate-100"
        >
          <RotateCcw className="h-4 w-4" />
          Analyze Another Batch
        </button>
      </div>

      {Object.keys(batchResult.class_counts).length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
          <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Detected Class Distribution in Batch
          </p>
          <div className="flex flex-wrap gap-2">
            {Object.entries(batchResult.class_counts).map(([code, count]) => (
              <span
                key={code}
                className="inline-flex items-center gap-1.5 rounded-full border border-blue-200 bg-white px-3 py-1 text-xs font-semibold text-slate-800"
              >
                <span className="rounded bg-blue-600 px-1.5 py-0.5 text-white">
                  {code}
                </span>
                <span>
                  {count} {count === 1 ? "image" : "images"}
                </span>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {batchResult.items.map((item, idx) => {
          const top3 = [...item.scores].sort((a, b) => b.score - a.score).slice(0, 3);
          return (
            <div
              key={`${item.filename}-${idx}`}
              className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-5 shadow-xs"
            >
              <div>
                <div className="flex items-start gap-4">
                  {item.preview_image ? (
                    <div className="h-24 w-24 shrink-0 overflow-hidden rounded-lg border border-slate-200 bg-slate-50">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={item.preview_image}
                        alt={item.filename}
                        className="h-full w-full object-cover"
                      />
                    </div>
                  ) : null}

                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-slate-900">
                      {item.filename}
                    </p>
                    {item.status === "ok" && item.predicted_class ? (
                      <div className="mt-1.5">
                        <div className="flex items-center gap-2">
                          <span className="rounded bg-blue-600 px-2 py-0.5 text-xs font-bold text-white">
                            {item.predicted_class}
                          </span>
                          <span className="text-sm font-semibold text-slate-800">
                            {item.predicted_display_name}
                          </span>
                        </div>
                        <p className="mt-1 text-xs text-slate-500">
                          Top output score:{" "}
                          <strong className="text-slate-800">
                            {((item.top_score ?? 0) * 100).toFixed(2)}%
                          </strong>{" "}
                          • {item.processing_time_ms?.toFixed(1)} ms
                        </p>
                      </div>
                    ) : (
                      <p className="mt-1.5 text-xs text-red-600">
                        {item.error || "Invalid image"}
                      </p>
                    )}
                  </div>
                </div>

                {top3.length > 0 && (
                  <div className="mt-4 space-y-1.5 border-t border-slate-100 pt-3">
                    {top3.map((s) => (
                      <div key={s.code} className="flex items-center justify-between text-xs">
                        <span className="text-slate-600">
                          {s.code} ({s.display_name})
                        </span>
                        <span className="font-mono font-semibold text-slate-800">
                          {(s.score * 100).toFixed(2)}%
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {item.status === "ok" && (
                <div className="mt-4 pt-2">
                  <button
                    type="button"
                    disabled={loadingGradcamIndex !== null}
                    onClick={() => onInspectGradcam(idx)}
                    className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-800 transition hover:bg-slate-100 disabled:opacity-50"
                  >
                    {loadingGradcamIndex === idx ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        Generating Grad-CAM...
                      </>
                    ) : (
                      <>
                        <Eye className="h-3.5 w-3.5" />
                        View Grad-CAM for This Image
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
