import { jsPDF } from "jspdf";
import { MEDICAL_DISCLAIMER } from "@/lib/constants";
import { AnalysisResult } from "@/types/api";

export function downloadAnalysisPdf(
  result: AnalysisResult,
  fileName: string
): void {
  const { prediction, gradcam } = result;
  const doc = new jsPDF({ unit: "pt", format: "letter" });
  const margin = 44;
  let y = 48;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(15, 23, 42);
  doc.text("Skin Lesion AI Analyzer — Research Report", margin, y);
  y += 20;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(71, 85, 105);
  doc.text(
    `File: ${fileName}  |  Generated: ${new Date().toISOString()}`,
    margin,
    y
  );
  y += 22;

  doc.setDrawColor(203, 213, 225);
  doc.line(margin, y, 612 - margin, y);
  y += 18;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text(
    `Predicted Class: ${prediction.predicted_class} — ${prediction.predicted_display_name}`,
    margin,
    y
  );
  y += 18;

  doc.setFont("helvetica", "normal");
  doc.setFontSize(10);
  doc.text(
    `Model: ${prediction.model_info.architecture} (${prediction.model_info.experiment_id}, ${prediction.model_info.training_strategy})`,
    margin,
    y
  );
  y += 15;
  doc.text(
    `Inference Device: ${prediction.model_info.device.toUpperCase()}  |  Processing Time: ${prediction.processing_time_ms.toFixed(2)} ms`,
    margin,
    y
  );
  y += 24;

  doc.setFont("helvetica", "bold");
  doc.setFontSize(11);
  doc.text("Seven-Class Model Output Scores (Uncalibrated)", margin, y);
  y += 16;

  const sortedScores = [...prediction.scores].sort((a, b) => b.score - a.score);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  for (const item of sortedScores) {
    const pct = (item.score * 100).toFixed(2);
    doc.text(`${item.code} (${item.display_name}): ${pct}%`, margin + 8, y);
    y += 14;
  }

  y += 14;
  if (gradcam) {
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.text(`Grad-CAM Visualization (${gradcam.target_layer})`, margin, y);
    y += 12;

    const imgSize = 155;
    const gap = 16;
    try {
      doc.addImage(gradcam.original_image, "PNG", margin, y, imgSize, imgSize);
      doc.addImage(
        gradcam.gradcam_heatmap,
        "PNG",
        margin + imgSize + gap,
        y,
        imgSize,
        imgSize
      );
      doc.addImage(
        gradcam.gradcam_overlay,
        "PNG",
        margin + (imgSize + gap) * 2,
        y,
        imgSize,
        imgSize
      );
      y += imgSize + 14;
      doc.setFontSize(8.5);
      doc.setTextColor(71, 85, 105);
      doc.text("Original (224x224)", margin, y);
      doc.text("Grad-CAM Heatmap", margin + imgSize + gap, y);
      doc.text("Grad-CAM Overlay", margin + (imgSize + gap) * 2, y);
      y += 18;
    } catch {
      y += 10;
    }
  }

  doc.setFont("helvetica", "bold");
  doc.setFontSize(10);
  doc.setTextColor(153, 27, 27);
  doc.text("Research & Medical Disclaimer", margin, y);
  y += 14;
  doc.setFont("helvetica", "normal");
  doc.setFontSize(8.5);
  doc.setTextColor(51, 65, 85);
  const disclaimerLines = doc.splitTextToSize(MEDICAL_DISCLAIMER, 612 - margin * 2);
  doc.text(disclaimerLines, margin, y);

  const safeBase = fileName.replace(/\.[^.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "_");
  doc.save(`skin_lesion_analysis_${safeBase || "report"}.pdf`);
}
