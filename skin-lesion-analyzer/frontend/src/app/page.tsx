"use client";

import { useEffect, useRef, useState } from "react";
import { PredictionDetailsSection } from "@/components/gradcam/PredictionDetailsSection";
import { Footer } from "@/components/layout/Footer";
import { Header } from "@/components/layout/Header";
import { Hero } from "@/components/layout/Hero";
import { MedicalDisclaimer } from "@/components/research/MedicalDisclaimer";
import { MethodologySection } from "@/components/research/MethodologySection";
import { PerformanceSection } from "@/components/research/PerformanceSection";
import { TeamSection } from "@/components/research/TeamSection";
import { BatchResultsSection } from "@/components/results/BatchResultsSection";
import { UnifiedUploadSection } from "@/components/upload/UnifiedUploadSection";
import { predictLesion, predictLesionGradcam } from "@/services/api";
import { UploadedImageItem } from "@/types/api";

const MAX_BATCH_IMAGES = 10;
const ALLOWED_MIME_TYPES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
]);
const ALLOWED_EXTS = [".jpg", ".jpeg", ".png", ".webp"];

function isValidImageFile(file: File): boolean {
  if (ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) return true;
  const lowerName = file.name.toLowerCase();
  return ALLOWED_EXTS.some((ext) => lowerName.endsWith(ext));
}

function makeFileId(file: File): string {
  return `${file.name}-${file.size}-${file.lastModified}`;
}

export default function HomePage() {
  const [items, setItems] = useState<UploadedImageItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [uploadMessage, setUploadMessage] = useState<{
    type: "error" | "warning" | "info";
    text: string;
  } | null>(null);

  const itemsRef = useRef<UploadedImageItem[]>([]);
  itemsRef.current = items;

  useEffect(() => {
    return () => {
      itemsRef.current.forEach((item) => URL.revokeObjectURL(item.objectUrl));
    };
  }, []);

  const handleAddFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;

    const incoming = Array.from(fileList);
    const existingIds = new Set(items.map((item) => item.id));
    const accepted: UploadedImageItem[] = [];
    let invalidCount = 0;
    let duplicateCount = 0;
    let skippedCapCount = 0;

    for (const file of incoming) {
      if (!isValidImageFile(file)) {
        invalidCount += 1;
        continue;
      }
      const id = makeFileId(file);
      if (
        existingIds.has(id) ||
        accepted.some((existing) => existing.id === id)
      ) {
        duplicateCount += 1;
        continue;
      }
      if (items.length + accepted.length >= MAX_BATCH_IMAGES) {
        skippedCapCount += 1;
        continue;
      }
      accepted.push({
        id,
        file,
        objectUrl: URL.createObjectURL(file),
        status: "idle",
        prediction: null,
        gradcam: null,
        gradcamLoading: false,
        gradcamError: null,
        error: null,
      });
    }

    if (accepted.length > 0) {
      setItems((prev) => [...prev, ...accepted]);
    }

    if (skippedCapCount > 0) {
      setUploadMessage({
        type: "warning",
        text: `Only ${MAX_BATCH_IMAGES} images allowed. ${skippedCapCount} ${
          skippedCapCount === 1 ? "was" : "were"
        } skipped.`,
      });
    } else if (invalidCount > 0) {
      setUploadMessage({
        type: "error",
        text: `${invalidCount} non-image or unsupported ${
          invalidCount === 1 ? "file was" : "files were"
        } rejected. Use JPG, PNG, or WEBP.`,
      });
    } else if (duplicateCount > 0) {
      setUploadMessage({
        type: "info",
        text: `${duplicateCount} duplicate ${
          duplicateCount === 1 ? "image was" : "images were"
        } ignored.`,
      });
    } else {
      setUploadMessage(null);
    }
  };

  const handleRemoveItem = (id: string) => {
    setItems((prev) => {
      const target = prev.find((item) => item.id === id);
      if (target) {
        URL.revokeObjectURL(target.objectUrl);
      }
      return prev.filter((item) => item.id !== id);
    });
    if (selectedId === id) {
      setSelectedId(null);
    }
    setUploadMessage(null);
  };

  const handleClearAll = () => {
    items.forEach((item) => URL.revokeObjectURL(item.objectUrl));
    setItems([]);
    setSelectedId(null);
    setUploadMessage(null);
  };

  const loadGradcamForItem = async (id: string, file: File) => {
    setItems((prev) =>
      prev.map((item) =>
        item.id === id
          ? { ...item, gradcamLoading: true, gradcamError: null }
          : item
      )
    );
    try {
      const gc = await predictLesionGradcam(file);
      setItems((prev) =>
        prev.map((item) =>
          item.id === id
            ? { ...item, gradcam: gc, gradcamLoading: false }
            : item
        )
      );
    } catch (err) {
      setItems((prev) =>
        prev.map((item) =>
          item.id === id
            ? {
                ...item,
                gradcamLoading: false,
                gradcamError:
                  err instanceof Error
                    ? err.message
                    : "Failed to generate Grad-CAM.",
              }
            : item
        )
      );
    }
  };

  const handleAnalyze = async () => {
    if (items.length === 0 || isAnalyzing) return;
    setIsAnalyzing(true);
    setUploadMessage(null);

    const snapshot = [...items];
    setItems((prev) =>
      prev.map((item) => ({
        ...item,
        status: "queued",
        error: null,
        prediction: null,
        gradcam: null,
        gradcamError: null,
      }))
    );

    let firstSucceededId: string | null = null;

    for (const current of snapshot) {
      setItems((prev) =>
        prev.map((item) =>
          item.id === current.id ? { ...item, status: "analyzing" } : item
        )
      );

      try {
        const prediction = await predictLesion(current.file);
        if (!firstSucceededId) {
          firstSucceededId = current.id;
          setSelectedId(current.id);
        }
        setItems((prev) =>
          prev.map((item) =>
            item.id === current.id
              ? { ...item, status: "done", prediction }
              : item
          )
        );
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Prediction failed.";
        setItems((prev) =>
          prev.map((item) =>
            item.id === current.id
              ? { ...item, status: "failed", error: message }
              : item
          )
        );
      }
    }

    setIsAnalyzing(false);

    if (firstSucceededId) {
      const firstFile = snapshot.find((i) => i.id === firstSucceededId)?.file;
      if (firstFile) {
        void loadGradcamForItem(firstSucceededId, firstFile);
      }
    }
  };

  const handleSelectDetails = (id: string) => {
    setSelectedId(id);
    const target = items.find((item) => item.id === id);
    if (target && !target.gradcam && !target.gradcamLoading) {
      void loadGradcamForItem(id, target.file);
    }
    document.getElementById("details")?.scrollIntoView({ behavior: "smooth" });
  };

  const hasResults = items.some((item) => item.status !== "idle");
  const completedItems = items.filter(
    (item) => item.status === "done" && item.prediction !== null
  );
  const selectedItem =
    completedItems.find((item) => item.id === selectedId) ??
    completedItems[0] ??
    null;

  return (
    <div className="flex min-h-screen flex-col overflow-x-clip bg-[#F5F7FA] text-[#1E293B]">
      <Header showResults={hasResults} />
      <main className="flex-1">
        <Hero />
        <UnifiedUploadSection
          items={items}
          isAnalyzing={isAnalyzing}
          uploadMessage={uploadMessage}
          onAddFiles={handleAddFiles}
          onRemoveItem={handleRemoveItem}
          onClearAll={handleClearAll}
          onAnalyze={handleAnalyze}
        />
        {hasResults && (
          <>
            <BatchResultsSection
              items={items}
              selectedId={selectedItem?.id ?? null}
              onSelectItem={handleSelectDetails}
            />
            <PredictionDetailsSection
              completedItems={completedItems}
              selectedItem={selectedItem}
              onSelectItem={handleSelectDetails}
            />
          </>
        )}
        <MethodologySection />
        <PerformanceSection />
        <TeamSection />
        <MedicalDisclaimer />
      </main>
      <Footer showResults={hasResults} />
    </div>
  );
}
