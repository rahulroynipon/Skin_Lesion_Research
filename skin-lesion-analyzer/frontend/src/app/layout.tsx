import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Skin Lesion AI Analyzer — City University CSE Research",
  description:
    "Academic research prototype for multi-class skin lesion classification using EfficientNet-B0 (EXP-03) and Grad-CAM. City University, Department of CSE, Dhaka, Bangladesh.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#F5F7FA] font-sans text-[#1E293B] antialiased">
        {children}
      </body>
    </html>
  );
}
