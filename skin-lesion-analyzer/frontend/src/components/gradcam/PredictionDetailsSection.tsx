"use client";

import { useState } from "react";
import { AlertCircle, Download, Loader2 } from "lucide-react";
import { GRADCAM_EXPLANATION } from "@/lib/constants";
import { downloadAnalysisPdf } from "@/lib/pdfReport";
import { UploadedImageItem } from "@/types/api";

interface PredictionDetailsSectionProps {
  completedItems: UploadedImageItem[];
  selectedItem: UploadedImageItem | null;
  onSelectItem: (id: string) => void;
}

export function PredictionDetailsSection({
  completedItems,
  selectedItem,
  onSelectItem,
}: PredictionDetailsSectionProps) {
  const [overlayOpacity, setOverlayOpacity] = useState(55);

  const sortedScores = selectedItem?.prediction
    ? [...selectedItem.prediction.scores].sort((a, b) => b.score - a.score)
    : [];
  const topClass = sortedScores[0]?.code ?? selectedItem?.prediction?.predicted_class;
  const topScorePct = sortedScores[0]
    ? (sortedScores[0].score * 100).toFixed(2)
    : null;

  return (
    <section id="details" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
              Individual Prediction Details &amp; Grad-CAM
            </h2>
            <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
              Inspect class probability distributions and spatial attention
              heatmaps for each analyzed image.
            </p>
          </div>

          {selectedItem?.prediction && (
            <button
              type="button"
              onClick={() =>
                downloadAnalysisPdf(
                  {
                    prediction: selectedItem.prediction!,
                    gradcam: selectedItem.gradcam,
                    gradcamError: selectedItem.gradcamError,
                  },
                  selectedItem.file.name
                )
              }
              className="inline-flex h-11 items-center gap-2 rounded-lg border border-[#0B1F3A] bg-white px-4 text-sm font-medium text-[#0B1F3A] transition-colors duration-150 hover:bg-[#F5F7FA]"
            >
              <Download className="h-4 w-4" />
              Download PDF Report
            </button>
          )}
        </div>

        {completedItems.length === 0 || !selectedItem || !selectedItem.prediction ? (
          <div className="rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] p-8 text-center text-base text-[#64748B]">
            Select an analyzed image from the results table above to inspect
            seven-class probabilities and Grad-CAM attention.
          </div>
        ) : (
          <div className="space-y-6">
            {/* Thumbnail strip */}
            {completedItems.length > 1 && (
              <div className="flex items-center gap-3 overflow-x-auto pb-2">
                {completedItems.map((item) => {
                  const isActive = item.id === selectedItem.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => onSelectItem(item.id)}
                      aria-label={`Inspect ${item.file.name}`}
                      className={`flex shrink-0 items-center gap-2.5 rounded-xl border p-2 text-left transition-colors duration-150 ${
                        isActive
                          ? "border-2 border-[#0F9D9A] bg-[#E6F6F5]"
                          : "border-[#E2E8F0] bg-white hover:bg-[#F5F7FA]"
                      }`}
                    >
                      {/* eslint-disable-next-line @next/next/img-element */}
                      <img
                        src={item.objectUrl}
                        alt={`Thumbnail for ${item.file.name}`}
                        className="h-10 w-10 rounded-lg object-cover"
                      />
                      <div className="max-w-[130px]">
                        <p className="truncate text-[13px] font-medium text-[#0B1F3A]">
                          {item.file.name}
                        </p>
                        <p className="text-[12px] text-[#64748B]">
                          {item.prediction?.predicted_class}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}

            {/* Prediction Summary Header */}
            <div className="rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] p-6">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="text-[13px] font-medium text-[#64748B]">
                    Selected Image: {selectedItem.file.name}
                  </p>
                  <div className="mt-1 flex flex-wrap items-center gap-2.5">
                    <h3 className="text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
                      {selectedItem.prediction.predicted_display_name}
                    </h3>
                    <span className="rounded-full bg-[#E6F6F5] px-3 py-0.5 text-[13px] font-medium text-[#0B1F3A]">
                      {selectedItem.prediction.predicted_class}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap gap-6">
                  <div>
                    <p className="text-[13px] text-[#64748B]">Confidence</p>
                    <p className="text-xl font-semibold text-[#0B1F3A]">
                      {topScorePct}%
                    </p>
                  </div>
                  <div>
                    <p className="text-[13px] text-[#64748B]">Model</p>
                    <p className="text-sm font-medium text-[#1E293B]">
                      EfficientNet-B0, EXP-03
                    </p>
                  </div>
                </div>
              </div>
            </div>

            {/* Two-column Original | Grad-CAM Overlay */}
            <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-4">
                <h3 className="text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
                  Visual Attention (Grad-CAM)
                </h3>

                {selectedItem.gradcam && (
                  <label className="flex items-center gap-3 text-[13px] font-medium text-[#1E293B]">
                    <span>Overlay opacity ({overlayOpacity}%)</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={overlayOpacity}
                      onChange={(e) =>
                        setOverlayOpacity(Number(e.target.value))
                      }
                      className="h-2 w-32 cursor-pointer accent-[#0F9D9A]"
                    />
                  </label>
                )}
              </div>

              {selectedItem.gradcamLoading && (
                <div className="flex items-center justify-center gap-2 rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] py-16 text-sm text-[#64748B]">
                  <Loader2 className="h-4 w-4 animate-spin text-[#0F9D9A]" />
                  Generating Grad-CAM heatmap...
                </div>
              )}

              {selectedItem.gradcamError && !selectedItem.gradcam && (
                <div className="flex items-start gap-2.5 rounded-lg border border-[#E2E8F0] border-l-4 border-l-[#B45309] bg-[#FEF3C7] p-4 text-sm text-[#B45309]">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{selectedItem.gradcamError}</span>
                </div>
              )}

              {selectedItem.gradcam && (
                <>
                  <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                    <div className="overflow-hidden rounded-xl border border-[#E2E8F0] bg-[#F5F7FA]">
                      <div className="aspect-square w-full bg-white p-3">
                        {/* eslint-disable-next-line @next/next/img-element */}
                        <img
                          src={selectedItem.gradcam.original_image}
                          alt={`Preprocessed 224 by 224 original image of ${selectedItem.file.name}`}
                          className="h-full w-full rounded object-contain"
                        />
                      </div>
                      <div className="border-t border-[#E2E8F0] px-4 py-2.5 text-center text-[13px] font-medium text-[#1E293B]">
                        Original Image (224 × 224)
                      </div>
                    </div>

                    <div className="overflow-hidden rounded-xl border border-[#E2E8F0] bg-[#F5F7FA]">
                      <div className="relative aspect-square w-full bg-white p-3">
                        {/* eslint-disable-next-line @next/next/img-element */}
                        <img
                          src={selectedItem.gradcam.original_image}
                          alt=""
                          aria-hidden="true"
                          className="h-full w-full rounded object-contain"
                        />
                        {/* eslint-disable-next-line @next/next/img-element */}
                        <img
                          src={selectedItem.gradcam.gradcam_heatmap}
                          alt={`Grad-CAM attention overlay for ${selectedItem.file.name}`}
                          style={{ opacity: overlayOpacity / 100 }}
                          className="absolute inset-3 h-[calc(100%-1.5rem)] w-[calc(100%-1.5rem)] rounded object-contain"
                        />
                      </div>
                      <div className="border-t border-[#E2E8F0] px-4 py-2.5 text-center text-[13px] font-medium text-[#1E293B]">
                        Grad-CAM Overlay ({selectedItem.gradcam.target_layer})
                      </div>
                    </div>
                  </div>

                  <p className="mt-4 text-[13px] leading-[18px] text-[#64748B]">
                    {GRADCAM_EXPLANATION}
                  </p>
                </>
              )}
            </div>

            {/* Seven-class horizontal probability bars */}
            <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
              <h3 className="mb-4 text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
                Seven-Class Probability Distribution
              </h3>
              <div className="space-y-3">
                {sortedScores.map((item) => {
                  const pct = Math.max(0, Math.min(100, item.score * 100));
                  const isTop = item.code === topClass;
                  return (
                    <div key={item.code} className="space-y-1">
                      <div className="flex items-center justify-between text-sm">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[13px] font-medium text-[#0B1F3A]">
                            {item.code}
                          </span>
                          <span className="text-[#1E293B]">
                            {item.display_name}
                          </span>
                        </div>
                        <span className="font-mono text-[13px] font-medium text-[#0B1F3A]">
                          {pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                        <div
                          className={`h-full rounded-full ${
                            isTop ? "bg-[#0F9D9A]" : "bg-[#0B1F3A]/45"
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
