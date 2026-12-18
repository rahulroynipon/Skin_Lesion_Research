const METHODOLOGY_STEPS = [
  {
    step: "01",
    title: "Input image",
    description:
      "Accepts JPG, PNG, or WEBP dermoscopic images (1 to 10 per batch) and validates dimensions and file integrity.",
  },
  {
    step: "02",
    title: "Preprocessing",
    description:
      "Converts each image to RGB, resizes to 224 × 224 pixels, and applies ImageNet channel normalization.",
  },
  {
    step: "03",
    title: "EfficientNet-B0 (EXP-03)",
    description:
      "Runs inference using the EfficientNet-B0 checkpoint trained on HAM10000 with Weighted Random Sampling.",
  },
  {
    step: "04",
    title: "Softmax over 7 classes",
    description:
      "Produces probability scores across AKIEC, BCC, BKL, DF, MEL, NV, and VASC and selects the top-1 class.",
  },
  {
    step: "05",
    title: "Grad-CAM visualization",
    description:
      "Computes class-discriminative gradients on the final convolutional block to highlight influential image regions.",
  },
] as const;

export function MethodologySection() {
  return (
    <section id="methodology" className="bg-[#F5F7FA] py-12 md:py-[72px]">
      <div className="mx-auto max-w-[1120px] px-4 sm:px-6">
        <div className="mb-8">
          <h2 className="text-[28px] font-semibold leading-[36px] text-[#0B1F3A]">
            Research Methodology
          </h2>
          <p className="mt-2 max-w-[70ch] text-base leading-[26px] text-[#64748B]">
            End-to-end inference and explainability pipeline executed for each
            uploaded lesion image.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-5">
          {METHODOLOGY_STEPS.map((item) => (
            <div
              key={item.step}
              className="flex flex-col rounded-xl border border-[#E2E8F0] bg-white p-5"
            >
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-full bg-[#E6F6F5] text-[13px] font-semibold text-[#0B1F3A]">
                {item.step}
              </span>
              <h3 className="mt-3 text-[17px] font-semibold leading-[24px] text-[#0B1F3A]">
                {item.title}
              </h3>
              <p className="mt-2 text-sm leading-[22px] text-[#64748B]">
                {item.description}
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
