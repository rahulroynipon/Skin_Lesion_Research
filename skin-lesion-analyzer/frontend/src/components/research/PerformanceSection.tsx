import { RESEARCH_METRICS } from "@/lib/constants";

const CLASS_LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"] as const;

const CONFUSION_MATRIX: readonly (readonly number[])[] = [
  [32, 6, 2, 0, 3, 1, 0],
  [1, 60, 3, 0, 3, 4, 0],
  [7, 6, 114, 0, 18, 27, 0],
  [1, 1, 1, 9, 1, 2, 0],
  [4, 3, 12, 0, 104, 47, 2],
  [1, 8, 17, 0, 43, 902, 0],
  [0, 1, 1, 1, 0, 0, 19],
];

const PER_CLASS_METRICS = [
  { code: "AKIEC", precision: "69.57%", recall: "72.73%", f1: "71.11%", auc: "99.15%", support: 44 },
  { code: "BCC", precision: "70.59%", recall: "84.51%", f1: "76.92%", auc: "98.67%", support: 71 },
  { code: "BKL", precision: "76.00%", recall: "66.28%", f1: "70.81%", auc: "95.09%", support: 172 },
  { code: "DF", precision: "90.00%", recall: "60.00%", f1: "72.00%", auc: "99.29%", support: 15 },
  { code: "MEL", precision: "60.47%", recall: "60.47%", f1: "60.47%", auc: "92.39%", support: 172 },
  { code: "NV", precision: "91.76%", recall: "92.89%", f1: "92.32%", auc: "95.99%", support: 971 },
  { code: "VASC", precision: "90.48%", recall: "86.36%", f1: "88.37%", auc: "99.76%", support: 22 },
] as const;

export function PerformanceSection() {
  const internalCards = [
    { label: "Accuracy", value: RESEARCH_METRICS.internal.accuracy, pct: 84.53 },
    { label: "Macro Precision", value: RESEARCH_METRICS.internal.macroPrecision, pct: 78.41 },
    { label: "Macro Recall", value: RESEARCH_METRICS.internal.macroRecall, pct: 74.75 },
    { label: "Macro F1", value: RESEARCH_METRICS.internal.macroF1, pct: 76.0 },
    { label: "Macro ROC-AUC", value: RESEARCH_METRICS.internal.macroRocAuc, pct: 97.19 },
  ];

  const externalCards = [
    { label: "Accuracy", value: RESEARCH_METRICS.external.accuracy, delta: "-30.43 pp" },
    { label: "Macro F1", value: RESEARCH_METRICS.external.macroF1, delta: "-35.39 pp" },
    { label: "Macro ROC-AUC", value: RESEARCH_METRICS.external.macroRocAuc, delta: "-13.78 pp" },
  ];

  return (
    <section id="performance" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
              Model Performance Metrics
            </h2>
            <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
              Recorded evaluation metrics for {RESEARCH_METRICS.selectedModel} on{" "}
              {RESEARCH_METRICS.internal.dataset}.
            </p>
          </div>
          <span className="rounded-full border border-[#E2E8F0] bg-[#E6F6F5] px-3 py-1 text-[13px] font-medium text-[#0B1F3A]">
            Held-out Evaluation · EXP-03
          </span>
        </div>

        {/* Internal Test Metric Cards */}
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {internalCards.map((card) => (
            <div
              key={card.label}
              className="rounded-xl border border-[#E2E8F0] border-t-2 border-t-[#0F9D9A] bg-[#F5F7FA] p-5"
            >
              <p className="text-[13px] font-medium text-[#64748B]">
                {card.label}
              </p>
              <p className="mt-1.5 text-2xl font-semibold tabular-nums text-[#0B1F3A]">
                {card.value}
              </p>
              <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                <div
                  className="h-full rounded-full bg-[#0F9D9A]"
                  style={{ width: `${card.pct}%` }}
                />
              </div>
            </div>
          ))}
        </div>

        {/* Cross-Dataset External Evaluation */}
        <div className="mt-6 rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] p-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-center">
            <div className="lg:col-span-6">
              <p className="text-[12px] font-semibold uppercase tracking-wider text-[#64748B]">
                Cross-Dataset Generalization
              </p>
              <h3 className="mt-1 text-[18px] font-semibold leading-[26px] text-[#0B1F3A]">
                BCN20000 External Evaluation (n = 16,284)
              </h3>
              <p className="mt-1.5 max-w-[60ch] text-sm leading-[22px] text-[#64748B]">
                Evaluated unchanged without fine-tuning or recalibration to
                measure domain shift across independent clinical cohorts.
              </p>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:col-span-6">
              {externalCards.map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-[#E2E8F0] bg-white p-3.5"
                >
                  <p className="text-[12px] font-medium text-[#64748B]">
                    {item.label}
                  </p>
                  <p className="mt-1 text-lg font-semibold tabular-nums text-[#0B1F3A] sm:text-xl">
                    {item.value}
                  </p>
                  <p className="mt-0.5 text-[12px] tabular-nums text-[#64748B]">
                    {item.delta} vs. internal
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Confusion Matrix & Per-Class Metrics */}
        <div className="mt-8 grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-7">
            <div className="mb-4">
              <h3 className="text-[18px] font-semibold leading-[26px] text-[#0B1F3A]">
                HAM10000 Internal Test Confusion Matrix
              </h3>
              <p className="mt-1 text-[13px] leading-[18px] text-[#64748B]">
                Rows = true labels, columns = predicted labels (n = 1,467).
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[480px] border-collapse text-center text-[13px] tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] bg-[#F5F7FA] text-[#64748B]">
                    <th className="px-2.5 py-2 text-left font-medium">
                      True \ Pred
                    </th>
                    {CLASS_LABELS.map((cls) => (
                      <th
                        key={cls}
                        className="px-2 py-2 font-mono text-[12px] font-semibold uppercase text-[#0B1F3A]"
                      >
                        {cls}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {CONFUSION_MATRIX.map((row, rowIdx) => {
                    const rowLabel = CLASS_LABELS[rowIdx];
                    return (
                      <tr key={rowLabel}>
                        <th className="bg-[#F5F7FA] px-2.5 py-2 text-left font-mono text-[12px] font-semibold uppercase text-[#0B1F3A]">
                          {rowLabel}
                        </th>
                        {row.map((val, colIdx) => {
                          const isDiag = rowIdx === colIdx;
                          return (
                            <td
                              key={`${rowLabel}-${CLASS_LABELS[colIdx]}`}
                              className={`px-2 py-2 ${
                                isDiag
                                  ? "bg-[#E6F6F5] font-semibold text-[#0B1F3A]"
                                  : val > 0
                                  ? "text-[#1E293B]"
                                  : "text-slate-300"
                              }`}
                            >
                              {val}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-xl border border-[#E2E8F0] bg-white p-6 lg:col-span-5">
            <div className="mb-4">
              <h3 className="text-[18px] font-semibold leading-[26px] text-[#0B1F3A]">
                Per-Class Internal Metrics
              </h3>
              <p className="mt-1 text-[13px] leading-[18px] text-[#64748B]">
                Precision, recall, F1, and OvR ROC-AUC on HAM10000 test.
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[380px] border-collapse text-left text-[13px] tabular-nums">
                <thead>
                  <tr className="border-b border-[#E2E8F0] bg-[#F5F7FA] text-[12px] font-medium text-[#64748B]">
                    <th className="px-2.5 py-2">Class</th>
                    <th className="px-2 py-2 text-right">Prec</th>
                    <th className="px-2 py-2 text-right">Rec</th>
                    <th className="px-2 py-2 text-right">F1</th>
                    <th className="px-2 py-2 text-right">AUC</th>
                    <th className="px-2 py-2 text-right">n</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {PER_CLASS_METRICS.map((row) => (
                    <tr key={row.code}>
                      <td className="px-2.5 py-2 font-mono text-[12px] font-semibold text-[#0B1F3A]">
                        {row.code}
                      </td>
                      <td className="px-2 py-2 text-right text-[#1E293B]">
                        {row.precision}
                      </td>
                      <td className="px-2 py-2 text-right text-[#1E293B]">
                        {row.recall}
                      </td>
                      <td className="px-2 py-2 text-right font-semibold text-[#0B1F3A]">
                        {row.f1}
                      </td>
                      <td className="px-2 py-2 text-right text-[#64748B]">
                        {row.auc}
                      </td>
                      <td className="px-2 py-2 text-right text-[#64748B]">
                        {row.support}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <p className="mt-4 text-[13px] font-medium text-[#64748B]">
          Metrics reflect the held-out evaluation of EXP-03.
        </p>
      </div>
    </section>
  );
}
