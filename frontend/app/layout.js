import "./globals.css";

export const metadata = { title: "Lahore Smog Risk Advisory" };

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
