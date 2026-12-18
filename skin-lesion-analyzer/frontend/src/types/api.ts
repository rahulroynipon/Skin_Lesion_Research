export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string;
  experiment_id: string | null;
}

export interface ClassScore {
  code: string;
  display_name: string;
  score: number;
}

export interface PredictionModelInfo {
  experiment_id: string;
  architecture: string;
  training_strategy: string;
  device: string;
}

export interface PredictionResponse {
  predicted_class: string;
  predicted_display_name: string;
  scores: ClassScore[];
  processing_time_ms: number;
  model_info: PredictionModelInfo;
  disclaimer: string;
}

export interface GradCAMResponse {
  predicted_class: string;
  predicted_display_name: string;
  scores: ClassScore[];
  original_image: string;
  gradcam_heatmap: string;
  gradcam_overlay: string;
  target_layer: string;
  explanation: string;
  processing_time_ms: number;
  disclaimer: string;
}

export interface AnalysisResult {
  prediction: PredictionResponse;
  gradcam: GradCAMResponse | null;
  gradcamError: string | null;
}

export interface BatchPredictionItem {
  filename: string;
  status: "ok" | "error";
  predicted_class: string | null;
  predicted_display_name: string | null;
  top_score: number | null;
  scores: ClassScore[];
  preview_image: string | null;
  processing_time_ms: number | null;
  error: string | null;
}

export interface BatchPredictionResponse {
  total_images: number;
  succeeded: number;
  failed: number;
  class_counts: Record<string, number>;
  total_processing_time_ms: number;
  items: BatchPredictionItem[];
  model_info: PredictionModelInfo;
  disclaimer: string;
}

export type ItemAnalysisStatus =
  | "idle"
  | "queued"
  | "analyzing"
  | "done"
  | "failed";

export interface UploadedImageItem {
  id: string;
  file: File;
  objectUrl: string;
  status: ItemAnalysisStatus;
  prediction: PredictionResponse | null;
  gradcam: GradCAMResponse | null;
  gradcamLoading: boolean;
  gradcamError: string | null;
  error: string | null;
}
