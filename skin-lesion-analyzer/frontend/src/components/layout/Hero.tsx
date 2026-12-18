import { ArrowRight, Users } from "lucide-react";
import { RESEARCH_METRICS, SUPPORTED_CLASSES } from "@/lib/constants";

export function Hero() {
  return (
    <section
      id="hero"
      className="bg-[#F5F7FA] py-12 md:py-[72px]"
    >
      <div className="mx-auto grid max-w-[1120px] grid-cols-1 items-center gap-8 px-4 sm:px-6 lg:grid-cols-12">
        <div className="max-w-[720px] lg:col-span-7">
          <div className="inline-flex items-center rounded-full border border-[#E2E8F0] bg-[#E6F6F5] px-3 py-1 text-[12px] font-medium text-[#0B1F3A] sm:text-[13px]">
            EfficientNet-B0 · 7 classes · Research prototype
          </div>

          <h1 className="font-hero-serif mt-4 text-[30px] font-semibold leading-[38px] tracking-tight text-[#0B1F3A] sm:text-[40px] sm:leading-[48px]">
            AI-Based Skin Disease Detection from Skin Images
          </h1>

          <p className="mt-4 max-w-[70ch] text-base leading-[26px] text-[#1E293B]">
            This academic research prototype classifies dermoscopic skin lesion
            images across seven diagnostic categories and visualizes model
            spatial attention using Grad-CAM.
          </p>

          <p className="mt-3 text-[13px] font-medium leading-[18px] text-[#64748B]">
            City University · Department of CSE · Dhaka, Bangladesh
          </p>

          <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center">
            <a
              href="#upload"
              className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-[#0B1F3A] px-5 text-sm font-medium text-white transition-colors duration-150 hover:bg-[#14305A] sm:w-auto"
            >
              Start Analysis
              <ArrowRight className="h-4 w-4" />
            </a>
            <a
              href="#team"
              className="inline-flex h-11 w-full items-center justify-center gap-2 rounded-lg border border-[#0B1F3A] bg-white px-5 text-sm font-medium text-[#0B1F3A] transition-colors duration-150 hover:bg-[#F5F7FA] sm:w-auto"
            >
              <Users className="h-4 w-4" />
              Research Team
            </a>
          </div>
        </div>

        <div className="lg:col-span-5">
          <div className="rounded-xl border border-[#E2E8F0] bg-white p-6">
            <p className="text-[13px] font-medium uppercase tracking-wide text-[#64748B]">
              Model Summary
            </p>
            <h2 className="mt-1 text-lg font-semibold text-[#0B1F3A]">
              {RESEARCH_METRICS.selectedModel}
            </h2>
            <p className="mt-1 text-[13px] leading-[18px] text-[#64748B]">
              Trained on HAM10000 with {RESEARCH_METRICS.trainingStrategy} and
              evaluated for cross-dataset generalization on BCN20000.
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3 border-t border-[#E2E8F0] pt-4">
              <div>
                <p className="text-[13px] text-[#64748B]">HAM10000 Accuracy</p>
                <p className="text-xl font-semibold text-[#0B1F3A]">
                  {RESEARCH_METRICS.internal.accuracy}
                </p>
              </div>
              <div>
                <p className="text-[13px] text-[#64748B]">HAM10000 Macro F1</p>
                <p className="text-xl font-semibold text-[#0B1F3A]">
                  {RESEARCH_METRICS.internal.macroF1}
                </p>
              </div>
            </div>

            <div className="mt-4 border-t border-[#E2E8F0] pt-4">
              <p className="text-[13px] font-medium text-[#64748B]">
                Supported Lesion Categories (7)
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {SUPPORTED_CLASSES.map((cls) => (
                  <span
                    key={cls.code}
                    className="rounded-full bg-[#E6F6F5] px-2.5 py-0.5 text-[12px] font-medium text-[#0B1F3A]"
                    title={cls.displayName}
                  >
                    {cls.code}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
