import './globals.css';
import type { Metadata } from 'next';

export const metadata: Metadata = {
  title: 'SiteSafe AI - Industrial PPE Command Center',
  description: 'Real-time YOLOv11 PPE compliance monitoring and SQLite violation audit system.',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
