import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { HistoryTable } from "@/components/history/history-table";

export const metadata: Metadata = { title: "History" };

export default function HistoryPage() {
  return (
    <main className="mx-auto flex w-full max-w-[66rem] flex-1 flex-col gap-8 px-9 pt-32 pb-20">
      <div className="flex flex-wrap items-end justify-between gap-6">
        <div className="flex flex-col gap-2">
          <p className="label text-brand-green">Your scans</p>
          <h1 className="font-serif text-5xl text-brand-green italic">Scan history</h1>
          <p className="text-muted">Every scan you have run, newest first. Only you can see them.</p>
        </div>
        <Link href="/scan" className="label rounded-lg bg-brand-green px-6 py-3.5 font-bold text-white transition hover:bg-brand-green-deep">
          Start a new scan
        </Link>
      </div>
      {/* The page number comes from the URL, which is only known when the page is requested. */}
      <Suspense fallback={<div className="h-64 animate-pulse rounded-2xl border border-line bg-white motion-reduce:animate-none" />}>
        <HistoryTable />
      </Suspense>
    </main>
  );
}