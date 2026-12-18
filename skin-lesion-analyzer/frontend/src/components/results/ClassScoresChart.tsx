import { ClassScore } from "@/types/api";

interface ClassScoresChartProps {
  scores: ClassScore[];
  predictedClass: string;
}

export function ClassScoresChart({
  scores,
  predictedClass,
}: ClassScoresChartProps) {
  const sorted = [...scores].sort((a, b) => b.score - a.score);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
      <div className="mb-4 flex flex-col gap-1 sm:flex-row sm:items-center sm:justify-between">
        <h3 className="text-lg font-semibold text-slate-900">
          Seven-Class Model Output Scores
        </h3>
        <span className="text-xs font-medium text-slate-500">
          Uncalibrated softmax scores (not diagnostic confidence)
        </span>
      </div>

      <div className="space-y-3.5">
        {sorted.map((item) => {
          const pct = (item.score * 100).toFixed(2);
          const isTop = item.code === predictedClass;
          return (
            <div key={item.code}>
              <div className="mb-1 flex items-center justify-between text-sm">
                <div className="flex items-center gap-2">
                  <span
                    className={`inline-block w-14 rounded px-1.5 py-0.5 text-center text-xs font-bold ${
                      isTop
                        ? "bg-blue-600 text-white"
                        : "bg-slate-100 text-slate-700"
                    }`}
                  >
                    {item.code}
                  </span>
                  <span className="font-medium text-slate-800">
                    {item.display_name}
                  </span>
                </div>
                <span className="font-mono text-sm font-semibold text-slate-900">
                  {pct}%
                </span>
              </div>
              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    isTop ? "bg-blue-600" : "bg-slate-400"
                  }`}
                  style={{ width: `${Math.max(item.score * 100, 0.5)}%` }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
