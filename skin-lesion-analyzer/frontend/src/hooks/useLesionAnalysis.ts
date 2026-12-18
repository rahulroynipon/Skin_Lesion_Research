"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { predictLesion, predictLesionGradcam } from "@/services/api";
import { AnalysisResult } from "@/types/api";

const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);
const ALLOWED_EXT = /\.(jpe?g|png)$/i;
const MAX_SIZE_BYTES = 10 * 1024 * 1024;

export function useLesionAnalysis() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const activeUrlRef = useRef<string | null>(null);

  const revokePreview = useCallback(() => {
    if (activeUrlRef.current) {
      URL.revokeObjectURL(activeUrlRef.current);
      activeUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => revokePreview();
  }, [revokePreview]);

  const selectFile = useCallback(
    (file: File | null) => {
      setError(null);
      setResult(null);

      if (!file) {
        revokePreview();
        setSelectedFile(null);
        setPreviewUrl(null);
        return;
      }

      if (file.size === 0) {
        setError("Selected file is empty. Please choose a valid JPG or PNG image.");
        return;
      }

      if (file.size > MAX_SIZE_BYTES) {
        setError("File exceeds the 10 MB upload limit.");
        return;
      }

      if (!ALLOWED_TYPES.has(file.type) && !ALLOWED_EXT.test(file.name)) {
        setError("Unsupported file format. Please upload a JPG, JPEG, or PNG image.");
        return;
      }

      revokePreview();
      const url = URL.createObjectURL(file);
      activeUrlRef.current = url;
      setSelectedFile(file);
      setPreviewUrl(url);
    },
    [revokePreview]
  );

  const clearAll = useCallback(() => {
    revokePreview();
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
  }, [revokePreview]);

  const analyze = useCallback(async () => {
    if (!selectedFile || isAnalyzing) return;
    setIsAnalyzing(true);
    setError(null);

    try {
      const prediction = await predictLesion(selectedFile);
      let gradcam = null;
      let gradcamError: string | null = null;

      try {
        gradcam = await predictLesionGradcam(selectedFile);
      } catch (err) {
        gradcamError =
          err instanceof Error
            ? err.message
            : "Grad-CAM visualization could not be generated.";
      }

      setResult({ prediction, gradcam, gradcamError });
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Unable to analyze image. Please ensure the backend server is running.";
      setError(message);
    } finally {
      setIsAnalyzing(false);
    }
  }, [selectedFile, isAnalyzing]);

  return {
    selectedFile,
    previewUrl,
    isAnalyzing,
    error,
    result,
    selectFile,
    clearAll,
    analyze,
  };
}
