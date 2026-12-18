import { PredictionResponse } from "@/types/api";

interface PredictionSummaryProps {
  prediction: PredictionResponse;
}

export function PredictionSummary({ prediction }: PredictionSummaryProps) {
  const topScore =
    prediction.scores.find((s) => s.code === prediction.predicted_class)?.score ??
    0;

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">
            Predicted Lesion Class (Model Output)
          </p>
          <div className="mt-1.5 flex flex-wrap items-baseline gap-3">
            <span className="rounded-md bg-blue-600 px-3 py-1 text-xl font-bold text-white">
              {prediction.predicted_class}
            </span>
            <h3 className="text-2xl font-bold text-slate-900">
              {prediction.predicted_display_name}
            </h3>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-left sm:text-right">
          <p className="text-xs font-medium text-slate-500">
            Top Model Output Score
          </p>
          <p className="text-2xl font-bold text-slate-900">
            {(topScore * 100).toFixed(2)}%
          </p>
          <p className="text-[11px] text-slate-500">
            Uncalibrated softmax score
          </p>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-3 border-t border-slate-100 pt-4 text-sm sm:grid-cols-3">
        <div>
          <span className="text-slate-500">Architecture: </span>
          <span className="font-semibold text-slate-800">
            {prediction.model_info.architecture}
          </span>
        </div>
        <div>
          <span className="text-slate-500">Experiment: </span>
          <span className="font-semibold text-slate-800">
            {prediction.model_info.experiment_id} (
            {prediction.model_info.training_strategy})
          </span>
        </div>
        <div>
          <span className="text-slate-500">Processing Time: </span>
          <span className="font-semibold text-slate-800">
            {prediction.processing_time_ms.toFixed(2)} ms (
            {prediction.model_info.device.toUpperCase()})
          </span>
        </div>
      </div>
    </div>
  );
}
