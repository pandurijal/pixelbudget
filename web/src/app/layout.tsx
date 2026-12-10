import type { Metadata, Viewport } from "next";
import "./globals.css";

const TITLE = "Which pixels should a camera keep? | pixelbudget";
const DESCRIPTION =
  "A small experiment on learning which pixels a sensor should keep under a fixed budget, tested on MNIST. An educational re-implementation of an existing idea, with the code, results and limits.";

export const metadata: Metadata = {
  title: TITLE,
  description: DESCRIPTION,
  keywords: ["learned sensing", "pixel budget", "mask learning", "MNIST", "compressed sensing", "educational"],
  openGraph: { type: "website", title: TITLE, description: DESCRIPTION, locale: "en" },
  twitter: { card: "summary", title: TITLE, description: DESCRIPTION },
  // inline icon: avoids a separate favicon request
  icons: { icon: "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 8 8'%3E%3Crect width='8' height='8' fill='%2314161a'/%3E%3Crect x='2' y='2' width='2' height='2' fill='%23ff8a3d'/%3E%3Crect x='5' y='5' width='2' height='2' fill='%23ff8a3d'/%3E%3C/svg%3E" },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#fbfaf7",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
