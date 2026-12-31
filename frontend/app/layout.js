import "./globals.css";
import AppShell from "@/components/AppShell";

export const metadata = {
  title: "LogSentinel v2 — Analyst Console",
  description: "Hybrid anomaly detection, fault categorization, and XAI triage console.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#070b12] text-slate-200 antialiased">
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
