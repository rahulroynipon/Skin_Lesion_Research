export const MEDICAL_DISCLAIMER =
  "This application is a university research prototype developed for academic evaluation. Outputs are not a medical diagnosis and must not be used to make clinical decisions. It is not a substitute for a qualified dermatologist or clinician. Seek professional medical care for any skin concern.";

export const SLIM_DISCLAIMER =
  "Research prototype. Not a medical diagnosis.";

export const DERMOSCOPIC_NOTE =
  "The model was trained on dermoscopic images. Results on ordinary photographs may be unreliable. Images are not converted or altered to look dermoscopic.";

export const GRADCAM_EXPLANATION =
  "Warmer regions indicate areas that influenced the prediction more.";

export const SUPPORTED_CLASSES = [
  { code: "AKIEC", displayName: "Actinic keratoses" },
  { code: "BCC", displayName: "Basal cell carcinoma" },
  { code: "BKL", displayName: "Benign keratosis-like lesions" },
  { code: "DF", displayName: "Dermatofibroma" },
  { code: "MEL", displayName: "Melanoma" },
  { code: "NV", displayName: "Melanocytic nevi" },
  { code: "VASC", displayName: "Vascular lesions" },
] as const;

export const RESEARCH_METRICS = {
  title: "AI-Based Skin Disease Detection from Skin Images",
  paperTitle:
    "Cross-Dataset Generalization of EfficientNet-B0 and ResNet50 for Multi-Class Skin Lesion Classification",
  selectedModel: "EfficientNet-B0 (EXP-03)",
  trainingStrategy: "Weighted Random Sampling",
  internal: {
    dataset: "HAM10000 Internal Test (n = 1,467)",
    accuracy: "84.53%",
    macroPrecision: "78.41%",
    macroRecall: "74.75%",
    macroF1: "76.00%",
    macroRocAuc: "97.19%",
  },
  external: {
    dataset: "BCN20000 External Evaluation (n = 16,284)",
    accuracy: "54.10%",
    macroF1: "40.61%",
    macroRocAuc: "83.41%",
  },
} as const;

export const INSTITUTION_INFO = {
  university: "City University",
  city: "Dhaka, Bangladesh",
  department: "Department of Computer Science and Engineering (CSE)",
  researchTitle: "AI-Based Skin Disease Detection from Skin Images",
  supervisor: {
    name: "Naima Sultana Ayesha",
    role: "Lecturer · Research Supervisor",
    email: "naimaayesha72@gmail.com",
    initials: "NA",
    photo: "/images/supervisor-naima.jpg",
  },
  teamMembers: [
    {
      name: "Rahul Roy Nipon",
      role: "Research Team Member",
      email: "rahulroynipon@gmail.com",
      initials: "RN",
      photo: "/images/member-rahul.jpg",
      isPlaceholder: false,
    },
    {
      name: "Team Member 02",
      role: "Research Team Member",
      email: "Details to be added",
      initials: "02",
      photo: null,
      isPlaceholder: true,
    },
    {
      name: "Team Member 03",
      role: "Research Team Member",
      email: "Details to be added",
      initials: "03",
      photo: null,
      isPlaceholder: true,
    },
    {
      name: "Team Member 04",
      role: "Research Team Member",
      email: "Details to be added",
      initials: "04",
      photo: null,
      isPlaceholder: true,
    },
  ],
} as const;
