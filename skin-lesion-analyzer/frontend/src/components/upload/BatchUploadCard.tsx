"use client";

import React, { useRef, useState } from "react";
import { AlertCircle, Loader2, Trash2, UploadCloud, X } from "lucide-react";

interface BatchUploadCardProps {
  files: File[];
  isAnalyzing: boolean;
  error: string | null;
  onAddFiles: (newFiles: FileList | null) => void;
  onRemoveFile: (index: number) => void;
  onClearAll: () => void;
  onAnalyzeBatch: () => void;
}

export function BatchUploadCard({
  files,
  isAnalyzing,
  error,
  onAddFiles,
  onRemoveFile,
  onClearAll,
  onAnalyzeBatch,
}: BatchUploadCardProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">
            Upload Multiple Images for Side-by-Side Comparison
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Select up to 10 JPG, JPEG, or PNG images to run EXP-03 detection and compare predictions side-by-side.
          </p>
        </div>
        {files.length > 0 && (
          <span className="rounded-full bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700">
            {files.length} / 10 selected
          </span>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        className="hidden"
        onChange={(e) => {
          onAddFiles(e.target.files);
          e.target.value = "";
        }}
      />

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (!isAnalyzing) onAddFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-10 text-center transition ${
          isDragging
            ? "border-blue-500 bg-blue-50/70"
            : "border-slate-300 bg-slate-50/60 hover:border-blue-400 hover:bg-slate-50"
        }`}
      >
        <UploadCloud className="h-9 w-9 text-blue-600" />
        <p className="mt-2.5 text-sm font-semibold text-slate-800">
          Drag and drop multiple images here, or click to browse
        </p>
        <p className="mt-1 text-xs text-slate-500">
          Up to 10 images per batch • JPG, JPEG, PNG
        </p>
      </div>

      {files.length > 0 && (
        <div className="mt-5 space-y-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-5">
            {files.map((file, idx) => (
              <div
                key={`${file.name}-${idx}`}
                className="relative rounded-lg border border-slate-200 bg-slate-50 p-2 text-xs"
              >
                <button
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() => onRemoveFile(idx)}
                  aria-label={`Remove ${file.name}`}
                  className="absolute right-1.5 top-1.5 rounded-full bg-white/90 p-1 text-slate-600 shadow-xs hover:text-red-600"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
                <p className="truncate pr-5 font-medium text-slate-800">
                  {file.name}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  {(file.size / 1024).toFixed(1)} KB
                </p>
              </div>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={onAnalyzeBatch}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-400"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Analyzing {files.length} images...
                </>
              ) : (
                `Analyze & Compare (${files.length})`
              )}
            </button>
            <button
              type="button"
              disabled={isAnalyzing}
              onClick={onClearAll}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-red-600 transition hover:bg-red-50 disabled:opacity-50"
            >
              <Trash2 className="h-4 w-4" />
              Clear All
            </button>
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
