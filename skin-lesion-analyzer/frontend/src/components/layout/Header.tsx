import { Microscope } from "lucide-react";

export function Header() {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
        <a href="#home" className="flex items-center gap-2.5 text-slate-900">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white">
            <Microscope className="h-5 w-5" />
          </span>
          <span className="text-base font-semibold tracking-tight sm:text-lg">
            Skin Lesion AI Analyzer
          </span>
        </a>

        <nav className="flex items-center gap-4 text-sm font-medium text-slate-600 sm:gap-6">
          <a href="#home" className="transition hover:text-blue-600">
            Home
          </a>
          <a href="#analyze" className="transition hover:text-blue-600">
            Analyze
          </a>
          <a href="#research" className="transition hover:text-blue-600">
            Research
          </a>
          <a href="#about" className="transition hover:text-blue-600">
            About
          </a>
        </nav>
      </div>
    </header>
  );
}
