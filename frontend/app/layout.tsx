import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Professor - Operating Systems",
  description: "RAG-based OS tutor for GATE preparation"
};

export default function RootLayout({
  children
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

