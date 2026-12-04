import type { Metadata, Viewport } from "next";
import { JetBrains_Mono } from "next/font/google";

import "@/styles/main.scss";

const jetbrainsMono = JetBrains_Mono({
  weight: ["400", "500", "700"],
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
});

export const metadata: Metadata = {
  title: { default: "Ask the Docs", template: "%s · Ask the Docs" },
  description:
    "Answers to questions about the Umbraco CMS 17 docs, with the pages each answer came from",
};

export const viewport: Viewport = {
  themeColor: "#0b0e14",
  colorScheme: "dark",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en-GB" className={jetbrainsMono.variable}>
      <body className="page">{children}</body>
    </html>
  );
}
