export function AboutSection() {
  return (
    <section id="about" className="border-t border-slate-200 bg-white py-14">
      <div className="mx-auto max-w-4xl px-4 sm:px-6">
        <h2 className="text-2xl font-bold text-slate-900">
          About This Research Demonstration
        </h2>
        <div className="mt-4 space-y-3 text-sm leading-relaxed text-slate-600 sm:text-base">
          <p>
            <strong>Skin Lesion AI Analyzer</strong> is an academic research
            prototype built to demonstrate multi-class dermoscopic image
            classification using our trained{" "}
            <strong>EfficientNet-B0 (EXP-03)</strong> model with Weighted Random
            Sampling.
          </p>
          <p>
            The underlying study investigates how class-imbalance handling
            strategies affect minority-class recognition on{" "}
            <strong>HAM10000</strong> and how well a model selected on internal
            testing generalizes to an independent institutional cohort (
            <strong>BCN20000</strong>).
          </p>
          <p>
            Uploaded images are processed strictly in memory for real-time
            inference and Grad-CAM attribution, and are never stored permanently.
          </p>
        </div>
      </div>
    </section>
  );
}
