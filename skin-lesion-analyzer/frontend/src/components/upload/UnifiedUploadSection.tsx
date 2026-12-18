"use client";

import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Info,
  Loader2,
  Plus,
  Trash2,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { DERMOSCOPIC_NOTE } from "@/lib/constants";
import { ItemAnalysisStatus, UploadedImageItem } from "@/types/api";

interface UnifiedUploadSectionProps {
  items: UploadedImageItem[];
  isAnalyzing: boolean;
  uploadMessage: { type: "error" | "warning" | "info"; text: string } | null;
  onAddFiles: (files: FileList | null) => void;
  onRemoveItem: (id: string) => void;
  onClearAll: () => void;
  onAnalyze: () => void;
}

function StatusChip({ status }: { status: ItemAnalysisStatus }) {
  if (status === "idle") return null;

  const config: Record<
    Exclude<ItemAnalysisStatus, "idle">,
    { label: string; classes: string; icon: React.ReactNode }
  > = {
    queued: {
      label: "Queued",
      classes: "bg-slate-100 text-[#64748B] border-[#E2E8F0]",
      icon: <Clock className="h-3 w-3" />,
    },
    analyzing: {
      label: "Analyzing",
      classes: "bg-[#E6F6F5] text-[#0B1F3A] border-[#0F9D9A]",
      icon: <Loader2 className="h-3 w-3 animate-spin" />,
    },
    done: {
      label: "Done",
      classes: "bg-emerald-50 text-[#15803D] border-emerald-200",
      icon: <CheckCircle2 className="h-3 w-3" />,
    },
    failed: {
      label: "Failed",
      classes: "bg-red-50 text-[#B91C1C] border-red-200",
      icon: <XCircle className="h-3 w-3" />,
    },
  };

  const current = config[status];
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-2 py-0.5 text-[12px] font-medium ${current.classes}`}
    >
      {current.icon}
      {current.label}
    </span>
  );
}

export function UnifiedUploadSection({
  items,
  isAnalyzing,
  uploadMessage,
  onAddFiles,
  onRemoveItem,
  onClearAll,
  onAnalyze,
}: UnifiedUploadSectionProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const isMaxReached = items.length >= 10;

  const openFilePicker = () => {
    if (!isMaxReached && !isAnalyzing) {
      inputRef.current?.click();
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (!isMaxReached && !isAnalyzing) {
      onAddFiles(e.dataTransfer.files);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openFilePicker();
    }
  };

  const messageBorderColor =
    uploadMessage?.type === "error"
      ? "border-l-[#B91C1C] bg-red-50 text-[#B91C1C]"
      : uploadMessage?.type === "warning"
      ? "border-l-[#B45309] bg-[#FEF3C7] text-[#B45309]"
      : "border-l-[#0F9D9A] bg-[#E6F6F5] text-[#0B1F3A]";

  return (
    <section id="upload" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
              Image Upload and Preview
            </h2>
            <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
              Upload one dermoscopic image or a batch of up to 10 images to run
              seven-class prediction and Grad-CAM attention visualization.
            </p>
          </div>

          <span className="rounded-full border border-[#E2E8F0] bg-[#F5F7FA] px-3 py-1 text-[13px] font-medium tabular-nums text-[#0B1F3A]">
            {items.length} / 10 images
          </span>
        </div>

        <div className="overflow-hidden rounded-xl border border-[#E2E8F0] bg-white">
          <div className="p-6">
            <input
              ref={inputRef}
              type="file"
              multiple
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                onAddFiles(e.target.files);
                e.target.value = "";
              }}
            />

            {items.length === 0 ? (
              <div
                role="button"
                tabIndex={0}
                aria-label="Upload skin lesion images"
                onClick={openFilePicker}
                onKeyDown={handleKeyDown}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition-colors duration-150 ${
                  isDragging
                    ? "border-[#0F9D9A] bg-[#E6F6F5]"
                    : "border-[#CBD5E1] bg-[#F5F7FA] hover:border-[#0F9D9A]"
                }`}
              >
                <div className="mb-3.5 flex h-12 w-12 items-center justify-center rounded-full border border-[#E2E8F0] bg-white text-[#0B1F3A]">
                  <Upload className="h-5 w-5" />
                </div>
                <p className="text-base font-medium text-[#0B1F3A]">
                  Drag &amp; drop images here or{" "}
                  <span className="font-semibold underline decoration-[#0F9D9A] underline-offset-4">
                    Browse
                  </span>
                </p>
                <p className="mt-1.5 text-[13px] leading-[18px] text-[#64748B]">
                  JPG, PNG, WEBP · up to 10 images per batch
                </p>
              </div>
            ) : (
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  if (!isMaxReached) setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
                className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border-2 border-dashed px-4 py-3 transition-colors duration-150 ${
                  isDragging
                    ? "border-[#0F9D9A] bg-[#E6F6F5]"
                    : "border-[#CBD5E1] bg-[#F5F7FA]"
                }`}
              >
                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={openFilePicker}
                    disabled={isMaxReached || isAnalyzing}
                    className="inline-flex h-11 items-center gap-2 rounded-lg border border-[#0B1F3A] bg-white px-4 text-sm font-medium text-[#0B1F3A] transition-colors duration-150 hover:bg-[#F5F7FA] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Plus className="h-4 w-4" />
                    {isMaxReached ? "Maximum reached" : "+ Add More Images"}
                  </button>
                  <span className="text-sm font-medium tabular-nums text-[#1E293B]">
                    {items.length} / 10 images
                  </span>
                </div>
                <span className="hidden text-[13px] text-[#64748B] sm:inline">
                  Drag &amp; drop additional JPG, PNG, or WEBP files here
                </span>
              </div>
            )}

            <div aria-live="polite" className="mt-4 space-y-2">
              {uploadMessage && (
                <div
                  className={`flex items-start gap-2.5 rounded-lg border border-[#E2E8F0] border-l-4 px-4 py-3 text-sm ${messageBorderColor}`}
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{uploadMessage.text}</span>
                </div>
              )}
            </div>

            {items.length > 0 && (
              <div className="mt-6 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-4">
                {items.map((item) => (
                  <div
                    key={item.id}
                    className="overflow-hidden rounded-xl border border-[#E2E8F0] bg-[#F5F7FA]"
                  >
                    <div className="relative aspect-square w-full bg-white">
                      {/* eslint-disable-next-line @next/next/img-element */}
                      <img
                        src={item.objectUrl}
                        alt={`Uploaded skin lesion preview ${item.file.name}`}
                        className="h-full w-full object-cover"
                      />
                      <button
                        type="button"
                        onClick={() => onRemoveItem(item.id)}
                        disabled={isAnalyzing}
                        aria-label={`Remove image ${item.file.name}`}
                        className="absolute right-2 top-2 inline-flex h-7 w-7 items-center justify-center rounded-full border border-[#E2E8F0] bg-white/95 text-[#1E293B] transition-colors duration-150 hover:bg-[#0B1F3A] hover:text-white disabled:opacity-50"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-t border-[#E2E8F0] bg-white px-3 py-2">
                      <span
                        className="truncate text-[13px] font-medium text-[#1E293B]"
                        title={item.file.name}
                      >
                        {item.file.name}
                      </span>
                      <StatusChip status={item.status} />
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="mt-6 flex flex-col-reverse gap-3 border-t border-[#E2E8F0] pt-5 sm:flex-row sm:items-center sm:justify-between">
              <button
                type="button"
                onClick={onClearAll}
                disabled={items.length === 0 || isAnalyzing}
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg border border-[#CBD5E1] bg-white px-4 text-sm font-medium text-[#1E293B] transition-colors duration-150 hover:border-[#0B1F3A] hover:bg-[#F5F7FA] disabled:cursor-not-allowed disabled:border-[#E2E8F0] disabled:text-slate-400 sm:w-auto"
              >
                <Trash2 className="h-4 w-4" />
                Clear all
              </button>

              <button
                type="button"
                onClick={onAnalyze}
                disabled={items.length === 0 || isAnalyzing}
                className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#0B1F3A] px-6 text-sm font-medium text-white transition-colors duration-150 hover:bg-[#14305A] disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 sm:w-auto"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Analyzing...
                  </>
                ) : (
                  `Analyze ${items.length === 1 ? "1 image" : `${items.length} images`}`
                )}
              </button>
            </div>
          </div>

          <div className="flex items-start gap-2.5 border-t border-[#E2E8F0] bg-[#F5F7FA] px-6 py-3.5 text-[13px] leading-[18px] text-[#64748B]">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#0B1F3A]" />
            <span>{DERMOSCOPIC_NOTE}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
