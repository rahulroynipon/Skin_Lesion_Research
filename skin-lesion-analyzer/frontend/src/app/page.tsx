"use client";

import { useState } from "react";
import { Download, RotateCcw } from "lucide-react";
import { GradCamPanels } from "@/components/gradcam/GradCamPanels";
import { Header } from "@/components/layout/Header";
import { Hero } from "@/components/layout/Hero";
import { AboutSection } from "@/components/research/AboutSection";
import { MedicalDisclaimer } from "@/components/research/MedicalDisclaimer";
import { ResearchSection } from "@/components/research/ResearchSection";
import { BatchComparisonResults } from "@/components/results/BatchComparisonResults";
import { ClassScoresChart } from "@/components/results/ClassScoresChart";
import { PredictionSummary } from "@/components/results/PredictionSummary";
import { BatchUploadCard } from "@/components/upload/BatchUploadCard";
import { ImageUploadCard } from "@/components/upload/ImageUploadCard";
import { useLesionAnalysis } from "@/hooks/useLesionAnalysis";
import { downloadAnalysisPdf } from "@/lib/pdfReport";
import { predictLesionBatch, predictLesionGradcam } from "@/services/api";
import { BatchPredictionResponse, GradCAMResponse } from "@/types/api";

export default function HomePage() {
  const [mode, setMode] = useState<"single" | "batch">("single");
  const {
    selectedFile,
    previewUrl,
    isAnalyzing,
    error,
    result,
    selectFile,
    clearAll,
    analyze,
  } = useLesionAnalysis();

  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [batchGradcam, setBatchGradcam] = useState<{
    filename: string;
    data: GradCAMResponse;
  } | null>(null);
  const [loadingGradcamIdx, setLoadingGradcamIdx] = useState<number | null>(null);

  const handleAddBatchFiles = (newFiles: FileList | null) => {
    if (!newFiles) return;
    setBatchError(null);
    setBatchResult(null);
    setBatchGradcam(null);
    const merged = [...batchFiles, ...Array.from(newFiles)].slice(0, 10);
    setBatchFiles(merged);
  };

  const handleAnalyzeBatch = async () => {
    if (batchFiles.length === 0 || batchLoading) return;
    setBatchLoading(true);
    setBatchError(null);
    setBatchGradcam(null);
    try {
      const res = await predictLesionBatch(batchFiles);
      setBatchResult(res);
    } catch (err) {
      setBatchError(
        err instanceof Error ? err.message : "Failed to analyze batch."
      );
    } finally {
      setBatchLoading(false);
    }
  };

  const handleInspectBatchGradcam = async (index: number) => {
    const file = batchFiles[index];
    if (!file) return;
    setLoadingGradcamIdx(index);
    try {
      const gc = await predictLesionGradcam(file);
      setBatchGradcam({ filename: file.name, data: gc });
    } catch (err) {
      setBatchError(
        err instanceof Error ? err.message : "Failed to generate Grad-CAM."
      );
    } finally {
      setLoadingGradcamIdx(null);
    }
  };

  return (
    <div className="flex min-h-screen flex-col bg-white">
      <Header />
      <main className="flex-1">
        <Hero />

        <section id="analyze" className="mx-auto max-w-5xl space-y-8 px-4 py-12 sm:px-6">
          <MedicalDisclaimer />

          <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => setMode("single")}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                mode === "single"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Single Image (with Grad-CAM)
            </button>
            <button
              type="button"
              onClick={() => setMode("batch")}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                mode === "batch"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Compare Multiple Images (Batch)
            </button>
          </div>

          {mode === "single" ? (
            <>
              <ImageUploadCard
                selectedFile={selectedFile}
                previewUrl={previewUrl}
                isAnalyzing={isAnalyzing}
                error={error}
                onSelectFile={selectFile}
                onAnalyze={analyze}
              />

              {result && (
                <div className="space-y-6">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <h2 className="text-xl font-bold text-slate-900">
                      Analysis Results
                    </h2>
                    <div className="flex flex-wrap gap-2.5">
                      <button
                        type="button"
                        onClick={() =>
                          downloadAnalysisPdf(
                            result,
                            selectedFile?.name || "skin_lesion_image"
                          )
                        }
                        className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-800"
                      >
                        <Download className="h-4 w-4" />
                        Download Result (PDF)
                      </button>
                      <button
                        type="button"
                        onClick={clearAll}
                        className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-700 transition hover:bg-slate-100"
                      >
                        <RotateCcw className="h-4 w-4" />
                        Analyze Another Image
                      </button>
                    </div>
                  </div>

                  <PredictionSummary prediction={result.prediction} />
                  <ClassScoresChart
                    scores={result.prediction.scores}
                    predictedClass={result.prediction.predicted_class}
                  />
                  <GradCamPanels
                    gradcam={result.gradcam}
                    error={result.gradcamError}
                  />
                  <MedicalDisclaimer />
                </div>
              )}
            </>
          ) : (
            <>
              <BatchUploadCard
                files={batchFiles}
                isAnalyzing={batchLoading}
                error={batchError}
                onAddFiles={handleAddBatchFiles}
                onRemoveFile={(idx) => {
                  setBatchFiles((prev) => prev.filter((_, i) => i !== idx));
                  setBatchResult(null);
                  setBatchGradcam(null);
                }}
                onClearAll={() => {
                  setBatchFiles([]);
                  setBatchResult(null);
                  setBatchGradcam(null);
                  setBatchError(null);
                }}
                onAnalyzeBatch={handleAnalyzeBatch}
              />

              {batchResult && (
                <div className="space-y-6">
                  <BatchComparisonResults
                    batchResult={batchResult}
                    loadingGradcamIndex={loadingGradcamIdx}
                    onInspectGradcam={handleInspectBatchGradcam}
                    onReset={() => {
                      setBatchFiles([]);
                      setBatchResult(null);
                      setBatchGradcam(null);
                      setBatchError(null);
                    }}
                  />

                  {batchGradcam && (
                    <div className="space-y-2">
                      <p className="text-sm font-semibold text-slate-700">
                        Grad-CAM Inspection: {batchGradcam.filename} (
                        {batchGradcam.data.predicted_class})
                      </p>
                      <GradCamPanels gradcam={batchGradcam.data} error={null} />
                    </div>
                  )}

                  <MedicalDisclaimer />
                </div>
              )}
            </>
          )}
        </section>

        <ResearchSection />
        <AboutSection />
      </main>

      <footer className="border-t border-slate-200 bg-slate-50 py-6 text-center text-xs text-slate-500">
        Skin Lesion AI Analyzer • Academic Research Demonstration (EXP-03 EfficientNet-B0) • Not for Clinical Diagnosis
      </footer>
    </div>
  );
}
