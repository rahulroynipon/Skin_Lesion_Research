import { ArrowDown } from "lucide-react";

export function Hero() {
  return (
    <section
      id="home"
      className="border-b border-slate-200 bg-slate-50/70 py-14 sm:py-20"
    >
      <div className="mx-auto max-w-4xl px-4 text-center sm:px-6">
        <span className="inline-block rounded-full border border-blue-200 bg-blue-50 px-3.5 py-1 text-xs font-semibold uppercase tracking-wide text-blue-700">
          Research Demonstration
        </span>
        <h1 className="mt-4 text-3xl font-bold tracking-tight text-slate-900 sm:text-5xl">
          AI-Powered Skin Lesion Analysis
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-base leading-relaxed text-slate-600 sm:text-lg">
          An academic research demonstration exploring deep learning-based
          multi-class skin lesion classification using EfficientNet-B0.
        </p>
        <div className="mt-8 flex justify-center">
          <a
            href="#analyze"
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2"
          >
            Analyze Image
            <ArrowDown className="h-4 w-4" />
          </a>
        </div>
      </div>
    </section>
  );
}
