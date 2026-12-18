"use client";

import { Download, RotateCcw } from "lucide-react";
import { GradCamPanels } from "@/components/gradcam/GradCamPanels";
import { Header } from "@/components/layout/Header";
import { Hero } from "@/components/layout/Hero";
import { AboutSection } from "@/components/research/AboutSection";
import { MedicalDisclaimer } from "@/components/research/MedicalDisclaimer";
import { ResearchSection } from "@/components/research/ResearchSection";
import { ClassScoresChart } from "@/components/results/ClassScoresChart";
import { PredictionSummary } from "@/components/results/PredictionSummary";
import { ImageUploadCard } from "@/components/upload/ImageUploadCard";
import { useLesionAnalysis } from "@/hooks/useLesionAnalysis";
import { downloadAnalysisPdf } from "@/lib/pdfReport";

export default function HomePage() {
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

  return (
    <div className="flex min-h-screen flex-col bg-white">
      <Header />
      <main className="flex-1">
        <Hero />

        <section id="analyze" className="mx-auto max-w-5xl space-y-8 px-4 py-12 sm:px-6">
          <MedicalDisclaimer />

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
