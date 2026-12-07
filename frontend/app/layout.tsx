import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "LLM Evaluation Framework",
  description: "Benchmark and compare local and cloud LLMs",
};

const NAV = [
  { href: "/", label: "Leaderboard" },
  { href: "/models", label: "Models" },
  { href: "/tasks", label: "Tasks" },
  { href: "/runs", label: "Runs" },
];

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-gray-950 text-gray-100 min-h-screen antialiased">
        <header className="border-b border-gray-800 px-6 py-4 flex items-center gap-4 sm:gap-8">
          <h1 className="whitespace-nowrap text-lg font-semibold tracking-tight">LLM Eval</h1>
          <nav className="flex gap-3 text-sm sm:gap-5">
            {NAV.map((n) => (
              <Link key={n.href} href={n.href} className="text-gray-400 hover:text-gray-100 transition-colors">
                {n.label}
              </Link>
            ))}
          </nav>
        </header>
        <main className="max-w-screen-2xl mx-auto px-6 py-8">{children}</main>
      </body>
    </html>
  );
}
