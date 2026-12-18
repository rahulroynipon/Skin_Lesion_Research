"use client";

import React, { useRef, useState } from "react";
import {
  AlertCircle,
  Loader2,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";

interface ImageUploadCardProps {
  selectedFile: File | null;
  previewUrl: string | null;
  isAnalyzing: boolean;
  error: string | null;
  onSelectFile: (file: File | null) => void;
  onAnalyze: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ImageUploadCard({
  selectedFile,
  previewUrl,
  isAnalyzing,
  error,
  onSelectFile,
  onAnalyze,
}: ImageUploadCardProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (files && files.length > 0) {
      onSelectFile(files[0]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (!isAnalyzing) {
      handleFiles(e.dataTransfer.files);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8">
      <div className="mb-5">
        <h2 className="text-xl font-semibold text-slate-900">
          Upload Dermoscopic Image
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Upload a JPG, JPEG, or PNG skin lesion image (max 10 MB) for EXP-03
          EfficientNet-B0 inference and Grad-CAM visualization.
        </p>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        className="hidden"
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {!selectedFile || !previewUrl ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-14 text-center transition ${
            isDragging
              ? "border-blue-500 bg-blue-50/70"
              : "border-slate-300 bg-slate-50/60 hover:border-blue-400 hover:bg-slate-50"
          }`}
        >
          <UploadCloud className="h-10 w-10 text-blue-600" />
          <p className="mt-3 text-sm font-semibold text-slate-800">
            Drag and drop a skin lesion image here, or click to browse
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supported formats: JPG, JPEG, PNG • Processed in memory only
          </p>
        </div>
      ) : (
        <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 sm:p-5">
          <div className="flex flex-col items-center gap-6 sm:flex-row sm:items-start">
            <div className="h-56 w-56 shrink-0 overflow-hidden rounded-lg border border-slate-200 bg-white">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrl}
                alt="Uploaded skin lesion preview"
                className="h-full w-full object-contain"
              />
            </div>

            <div className="flex flex-1 flex-col justify-between space-y-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Selected Image
                </p>
                <p className="mt-1 break-all text-base font-semibold text-slate-900">
                  {selectedFile.name}
                </p>
                <p className="mt-0.5 text-sm text-slate-600">
                  Size: {formatBytes(selectedFile.size)} • Type:{" "}
                  {selectedFile.type || "image"}
                </p>
              </div>

              <div className="flex flex-wrap gap-2.5">
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => inputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <RefreshCw className="h-4 w-4" />
                  Replace Image
                </button>
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => onSelectFile(null)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-red-600 transition hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  <Trash2 className="h-4 w-4" />
                  Remove Image
                </button>
              </div>

              <div className="pt-1">
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={onAnalyze}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-400 sm:w-auto"
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Analyzing image...
                    </>
                  ) : (
                    "Analyze Image"
                  )}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-4 flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 p-3.5 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
