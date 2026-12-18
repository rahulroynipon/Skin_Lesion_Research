import {
  CheckCircle2,
  Clock,
  Eye,
  Loader2,
  XCircle,
} from "lucide-react";
import { SLIM_DISCLAIMER } from "@/lib/constants";
import { ItemAnalysisStatus, UploadedImageItem } from "@/types/api";

interface BatchResultsSectionProps {
  items: UploadedImageItem[];
  selectedId: string | null;
  onSelectItem: (id: string) => void;
}

function StatusBadge({ status }: { status: ItemAnalysisStatus }) {
  if (status === "idle") {
    return <span className="text-[13px] text-[#64748B]">Pending</span>;
  }
  if (status === "queued") {
    return (
      <span className="inline-flex items-center gap-1 text-[13px] font-medium text-[#64748B]">
        <Clock className="h-3.5 w-3.5" />
        Queued
      </span>
    );
  }
  if (status === "analyzing") {
    return (
      <span className="inline-flex items-center gap-1 text-[13px] font-medium text-[#0B1F3A]">
        <Loader2 className="h-3.5 w-3.5 animate-spin text-[#0F9D9A]" />
        Analyzing
      </span>
    );
  }
  if (status === "done") {
    return (
      <span className="inline-flex items-center gap-1 text-[13px] font-medium text-[#15803D]">
        <CheckCircle2 className="h-3.5 w-3.5" />
        Done
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 text-[13px] font-medium text-[#B91C1C]">
      <XCircle className="h-3.5 w-3.5" />
      Failed
    </span>
  );
}

export function BatchResultsSection({
  items,
  selectedId,
  onSelectItem,
}: BatchResultsSectionProps) {
  const hasAnyAttempt = items.some((i) => i.status !== "idle");

  return (
    <section id="results" className="bg-[#F5F7FA] py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-6">
          <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
            Batch Prediction Results
          </h2>
          <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
            Predicted class labels and output scores from EfficientNet-B0
            (EXP-03) for each uploaded image.
          </p>
        </div>

        {!hasAnyAttempt ? (
          <div className="rounded-xl border border-[#E2E8F0] bg-white p-8 text-center text-base text-[#64748B]">
            Results will appear here after you analyze your images.
          </div>
        ) : (
          <>
            {/* Desktop Table */}
            <div className="hidden overflow-hidden rounded-xl border border-[#E2E8F0] bg-white md:block">
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] bg-[#F5F7FA] text-[13px] font-medium text-[#64748B]">
                      <th className="px-4 py-3">Thumbnail</th>
                      <th className="px-4 py-3">Filename</th>
                      <th className="px-4 py-3">Predicted Class</th>
                      <th className="px-4 py-3">Confidence</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3 text-right">Details</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E8F0]">
                    {items.map((item) => {
                      const topScore =
                        item.prediction?.scores && item.prediction.scores.length > 0
                          ? Math.max(...item.prediction.scores.map((s) => s.score))
                          : null;
                      const pct =
                        topScore !== null ? topScore * 100 : null;
                      const isLowConfidence =
                        pct !== null && pct < 50;
                      const isSelected = selectedId === item.id;

                      return (
                        <tr
                          key={item.id}
                          className={
                            isSelected ? "bg-[#E6F6F5]/50" : "bg-white"
                          }
                        >
                          <td className="px-4 py-3">
                            {/* eslint-disable-next-line @next/next/img-element */}
                            <img
                              src={item.objectUrl}
                              alt={`Thumbnail of ${item.file.name}`}
                              className="h-12 w-12 rounded-lg border border-[#E2E8F0] object-cover"
                            />
                          </td>
                          <td className="max-w-[200px] px-4 py-3 font-medium text-[#1E293B]">
                            <span className="block truncate" title={item.file.name}>
                              {item.file.name}
                            </span>
                            {item.error && (
                              <span className="mt-0.5 block text-[12px] text-[#B91C1C]">
                                {item.error}
                              </span>
                            )}
                          </td>
                          <td className="px-4 py-3">
                            {item.prediction ? (
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="rounded-full bg-[#E6F6F5] px-2.5 py-0.5 text-[12px] font-medium text-[#0B1F3A]">
                                  {item.prediction.predicted_class}
                                </span>
                                <span className="text-sm font-medium text-[#1E293B]">
                                  {item.prediction.predicted_display_name}
                                </span>
                              </div>
                            ) : (
                              <span className="text-[#64748B]">—</span>
                            )}
                          </td>
                          <td className="min-w-[180px] px-4 py-3">
                            {pct !== null ? (
                              <div>
                                <div className="mb-1 flex items-center justify-between gap-2 text-[13px]">
                                  <span className="font-medium text-[#0B1F3A]">
                                    {pct.toFixed(1)}%
                                  </span>
                                  {isLowConfidence && (
                                    <span className="rounded-full border border-[#E2E8F0] bg-[#F5F7FA] px-2 py-0.5 text-[12px] text-[#64748B]">
                                      Low confidence
                                    </span>
                                  )}
                                </div>
                                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                                  <div
                                    className="h-full rounded-full bg-[#0F9D9A]"
                                    style={{ width: `${Math.min(100, pct)}%` }}
                                  />
                                </div>
                              </div>
                            ) : (
                              <span className="text-[#64748B]">—</span>
                            )}
                          </td>
                          <td className="px-4 py-3">
                            <StatusBadge status={item.status} />
                          </td>
                          <td className="px-4 py-3 text-right">
                            <button
                              type="button"
                              disabled={item.status !== "done"}
                              onClick={() => onSelectItem(item.id)}
                              className="inline-flex h-11 items-center gap-1.5 rounded-lg border border-[#0B1F3A] bg-white px-3 text-sm font-medium text-[#0B1F3A] transition-colors duration-150 hover:bg-[#F5F7FA] disabled:cursor-not-allowed disabled:opacity-40"
                            >
                              <Eye className="h-4 w-4" />
                              View details
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Mobile Card List */}
            <div className="space-y-3 md:hidden">
              {items.map((item) => {
                const topScore =
                  item.prediction?.scores && item.prediction.scores.length > 0
                    ? Math.max(...item.prediction.scores.map((s) => s.score))
                    : null;
                const pct = topScore !== null ? topScore * 100 : null;
                const isLowConfidence = pct !== null && pct < 50;

                return (
                  <div
                    key={item.id}
                    className="rounded-xl border border-[#E2E8F0] bg-white p-4"
                  >
                    <div className="flex items-start gap-3">
                      {/* eslint-disable-next-line @next/next/img-element */}
                      <img
                        src={item.objectUrl}
                        alt={`Thumbnail of ${item.file.name}`}
                        className="h-14 w-14 shrink-0 rounded-lg border border-[#E2E8F0] object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-sm font-medium text-[#1E293B]">
                            {item.file.name}
                          </p>
                          <StatusBadge status={item.status} />
                        </div>

                        {item.prediction && (
                          <div className="mt-2 flex flex-wrap items-center gap-2">
                            <span className="rounded-full bg-[#E6F6F5] px-2.5 py-0.5 text-[12px] font-medium text-[#0B1F3A]">
                              {item.prediction.predicted_class}
                            </span>
                            <span className="text-sm text-[#1E293B]">
                              {item.prediction.predicted_display_name}
                            </span>
                          </div>
                        )}

                        {item.error && (
                          <p className="mt-1 text-[13px] text-[#B91C1C]">
                            {item.error}
                          </p>
                        )}
                      </div>
                    </div>

                    {pct !== null && (
                      <div className="mt-3">
                        <div className="mb-1 flex items-center justify-between text-[13px]">
                          <span className="font-medium text-[#0B1F3A]">
                            Confidence: {pct.toFixed(1)}%
                          </span>
                          {isLowConfidence && (
                            <span className="rounded-full border border-[#E2E8F0] bg-[#F5F7FA] px-2 py-0.5 text-[12px] text-[#64748B]">
                              Low confidence
                            </span>
                          )}
                        </div>
                        <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200">
                          <div
                            className="h-full rounded-full bg-[#0F9D9A]"
                            style={{ width: `${Math.min(100, pct)}%` }}
                          />
                        </div>
                      </div>
                    )}

                    <div className="mt-3">
                      <button
                        type="button"
                        disabled={item.status !== "done"}
                        onClick={() => onSelectItem(item.id)}
                        className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg border border-[#0B1F3A] bg-white px-4 text-sm font-medium text-[#0B1F3A] transition-colors duration-150 hover:bg-[#F5F7FA] disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        <Eye className="h-4 w-4" />
                        View details
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        )}

        <p
          aria-live="polite"
          className="mt-4 text-[13px] font-medium text-[#B45309]"
        >
          {SLIM_DISCLAIMER}
        </p>
      </div>
    </section>
  );
}
