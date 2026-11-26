import type { Metadata } from "next";
import Link from "next/link";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col items-center justify-center gap-5 px-6 pt-36 pb-24 text-center">
      <p className="label text-brand-green">Error 404</p>
      <h1 className="font-serif text-5xl text-brand-green italic">Page not found</h1>
      <p className="max-w-md text-muted">This link does not lead anywhere. It may be mistyped, or the page may have moved.</p>
      <div className="flex flex-wrap justify-center gap-3 pt-2">
        <Link href="/" className="label rounded-lg bg-brand-green px-6 py-3.5 font-bold text-white transition hover:bg-brand-green-deep">
          Go to the home page
        </Link>
        <Link
          href="/history"
          className="label rounded-lg border border-brand-green px-6 py-3.5 font-bold text-brand-green-deep transition hover:bg-brand-mint"
        >
          Your scans
        </Link>
      </div>
    </main>
  );
}