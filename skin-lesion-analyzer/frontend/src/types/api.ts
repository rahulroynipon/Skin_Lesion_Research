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
