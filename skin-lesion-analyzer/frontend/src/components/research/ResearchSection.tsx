import { RESEARCH_METRICS, SUPPORTED_CLASSES } from "@/lib/constants";

export function ResearchSection() {
  return (
    <section id="research" className="border-t border-slate-200 bg-slate-50/70 py-14">
      <div className="mx-auto max-w-6xl space-y-8 px-4 sm:px-6">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wide text-blue-700">
            Academic Research Context
          </p>
          <h2 className="mt-1 text-2xl font-bold text-slate-900">
            {RESEARCH_METRICS.title}
          </h2>
          <p className="mt-2 text-sm text-slate-600">
            Selected Model: <strong className="text-slate-900">{RESEARCH_METRICS.selectedModel}</strong>.
            Trained and validated on HAM10000 with lesion-grouped splitting, and independently evaluated on BCN20000.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <h3 className="text-base font-semibold text-slate-900">
              {RESEARCH_METRICS.internal.dataset}
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Source-domain unseen test split (0 lesion overlap with training)
            </p>
            <dl className="mt-4 grid grid-cols-3 gap-3 text-center">
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Accuracy</dt>
                <dd className="mt-1 text-lg font-bold text-slate-900">
                  {RESEARCH_METRICS.internal.accuracy}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Macro F1</dt>
                <dd className="mt-1 text-lg font-bold text-blue-700">
                  {RESEARCH_METRICS.internal.macroF1}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Macro ROC-AUC</dt>
                <dd className="mt-1 text-lg font-bold text-slate-900">
                  {RESEARCH_METRICS.internal.macroRocAuc}
                </dd>
              </div>
            </dl>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
            <h3 className="text-base font-semibold text-slate-900">
              {RESEARCH_METRICS.external.dataset}
            </h3>
            <p className="mt-1 text-xs text-slate-500">
              Independent cross-dataset cohort (demonstrating domain-shift drop)
            </p>
            <dl className="mt-4 grid grid-cols-3 gap-3 text-center">
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Accuracy</dt>
                <dd className="mt-1 text-lg font-bold text-slate-900">
                  {RESEARCH_METRICS.external.accuracy}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Macro F1</dt>
                <dd className="mt-1 text-lg font-bold text-amber-700">
                  {RESEARCH_METRICS.external.macroF1}
                </dd>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <dt className="text-xs text-slate-500">Macro ROC-AUC</dt>
                <dd className="mt-1 text-lg font-bold text-slate-900">
                  {RESEARCH_METRICS.external.macroRocAuc}
                </dd>
              </div>
            </dl>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="mb-3 text-base font-semibold text-slate-900">
            Seven Supported Diagnostic Categories
          </h3>
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {SUPPORTED_CLASSES.map((c) => (
              <div
                key={c.code}
                className="flex items-center gap-2.5 rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2 text-sm"
              >
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs font-bold text-white">
                  {c.code}
                </span>
                <span className="text-slate-700">{c.displayName}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
