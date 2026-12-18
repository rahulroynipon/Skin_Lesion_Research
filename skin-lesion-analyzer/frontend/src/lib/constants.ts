export const MEDICAL_DISCLAIMER =
  "This application is an academic research and educational demonstration. It is not a medical diagnostic tool and must not be used to make medical decisions. Model predictions may be incorrect, especially on images from different sources or acquisition conditions. Consult a qualified healthcare professional for medical concerns.";

export const GRADCAM_EXPLANATION =
  "Grad-CAM highlights image regions that contribute to the model's output. It does not prove that the model has identified a clinically meaningful feature.";

export const SUPPORTED_CLASSES = [
  { code: "AKIEC", displayName: "Actinic keratoses" },
  { code: "BCC", displayName: "Basal cell carcinoma" },
  { code: "BKL", displayName: "Benign keratosis-like lesions" },
  { code: "DF", displayName: "Dermatofibroma" },
  { code: "MEL", displayName: "Melanoma" },
  { code: "NV", displayName: "Melanocytic nevi" },
  { code: "VASC", displayName: "Vascular lesions" },
] as const;

export const RESEARCH_METRICS = {
  title:
    "Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification",
  selectedModel: "EfficientNet-B0 (EXP-03 — Weighted Random Sampling)",
  internal: {
    dataset: "HAM10000 Internal Test (n = 1,467)",
    accuracy: "84.53%",
    macroF1: "76.00%",
    macroRocAuc: "97.19%",
  },
  external: {
    dataset: "BCN20000 External Evaluation (n = 16,284)",
    accuracy: "54.10%",
    macroF1: "40.61%",
    macroRocAuc: "83.41%",
  },
} as const;
