import { RESEARCH_METRICS, SUPPORTED_CLASSES } from "@/lib/constants";

export function PerformanceSection() {
  const internalCards = [
    { label: "Accuracy", value: RESEARCH_METRICS.internal.accuracy },
    { label: "Macro Precision", value: RESEARCH_METRICS.internal.macroPrecision },
    { label: "Macro Recall", value: RESEARCH_METRICS.internal.macroRecall },
    { label: "Macro F1", value: RESEARCH_METRICS.internal.macroF1 },
    { label: "Macro ROC-AUC", value: RESEARCH_METRICS.internal.macroRocAuc },
  ];

  return (
    <section id="performance" className="bg-white py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-8">
          <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
            Model Performance Metrics
          </h2>
          <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
            Recorded evaluation metrics for {RESEARCH_METRICS.selectedModel} on{" "}
            {RESEARCH_METRICS.internal.dataset}.
          </p>
        </div>

        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {internalCards.map((card) => (
            <div
              key={card.label}
              className="rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] p-5"
            >
              <p className="text-[13px] font-medium text-[#64748B]">
                {card.label}
              </p>
              <p className="mt-1 text-2xl font-semibold text-[#0B1F3A]">
                {card.value}
              </p>
            </div>
          ))}
        </div>

        <div className="mt-6 rounded-xl border border-[#E2E8F0] bg-[#F5F7FA] p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="text-[18px] font-semibold text-[#0B1F3A]">
                Cross-Dataset External Evaluation ({RESEARCH_METRICS.external.dataset})
              </h3>
              <p className="mt-1 text-sm text-[#64748B]">
                Recorded generalization metrics when EXP-03 is evaluated
                unchanged on BCN20000.
              </p>
            </div>
            <div className="flex flex-wrap gap-6">
              <div>
                <p className="text-[13px] text-[#64748B]">Accuracy</p>
                <p className="text-lg font-semibold text-[#0B1F3A]">
                  {RESEARCH_METRICS.external.accuracy}
                </p>
              </div>
              <div>
                <p className="text-[13px] text-[#64748B]">Macro F1</p>
                <p className="text-lg font-semibold text-[#0B1F3A]">
                  {RESEARCH_METRICS.external.macroF1}
                </p>
              </div>
              <div>
                <p className="text-[13px] text-[#64748B]">Macro ROC-AUC</p>
                <p className="text-lg font-semibold text-[#0B1F3A]">
                  {RESEARCH_METRICS.external.macroRocAuc}
                </p>
              </div>
            </div>
          </div>
        </div>

        <div className="mt-8 rounded-xl border border-[#E2E8F0] bg-white p-6">
          <h3 className="text-[20px] font-semibold leading-[28px] text-[#0B1F3A]">
            HAM10000 Internal Test Confusion Matrix (EXP-03)
          </h3>
          <p className="mt-1 text-[13px] leading-[18px] text-[#64748B]">
            Seven canonical classes:{" "}
            {SUPPORTED_CLASSES.map((c) => c.code.toLowerCase()).join(", ")}.
          </p>

          <div className="mt-4 overflow-x-auto">
            {/* eslint-disable-next-line @next/next/img-element */}
            <img
              src="/images/exp03-confusion-matrix.png"
              alt="Confusion matrix for EXP-03 EfficientNet-B0 on HAM10000 internal test set across seven classes"
              className="mx-auto min-w-[540px] max-w-full rounded-lg border border-[#E2E8F0]"
            />
          </div>

          <p className="mt-4 text-[13px] font-medium text-[#64748B]">
            Metrics reflect the held-out evaluation of EXP-03.
          </p>
        </div>
      </div>
    </section>
  );
}
