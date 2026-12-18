import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Skin Lesion AI Analyzer — Research Demonstration",
  description:
    "Academic research demonstration for multi-class skin lesion classification using EfficientNet-B0 (EXP-03) and Grad-CAM.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        {children}
      </body>
    </html>
  );
}
