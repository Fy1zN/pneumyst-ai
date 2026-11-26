"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { ApiError, type AnalysisPage, type AnalysisSummary } from "@/lib/api";
import { useApi } from "@/lib/use-api";

const PAGE = 8;
const CHIP = {
  likely: "bg-[#fdecea] text-band-likely",
  possible: "bg-caution text-band-possible",
} as const;
const DOT = { likely: "bg-band-likely", possible: "bg-band-possible" } as const;

type State = { key: string; page: AnalysisPage } | { key: string; error: string };

function day(iso: string): string {
  return new Date(iso).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
}



function time(iso: string): string {
  return new Date(iso).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

function Chip({ finding }: { finding: AnalysisSummary["flagged"][number] }) {
  const band = finding.band === "likely" ? "likely" : "possible";
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ${CHIP[band]}`}>
      <span className={`size-1.5 rounded-full ${DOT[band]}`} aria-hidden="true" />
      {finding.display_name} · {band}
    </span>
  );
}

function Flagged({ item }: { item: AnalysisSummary }) {
  if (item.flagged.length === 0) return <span className="text-sm text-muted">Nothing flagged</span>;
  return (
    <span className="flex flex-wrap gap-1.5">
      {item.flagged.map((f) => (
        <Chip key={f.finding} finding={f} />
      ))}
    </span>
  );
}

function Status({ item }: { item: AnalysisSummary }) {
  const partial = item.status === "partial";
  return (
    <span className="flex items-center gap-2 text-sm">
      <span className={`size-2 rounded-full ${partial ? "bg-band-possible" : "bg-brand-green"}`} aria-hidden="true" />
      {partial ? "Partial" : "Complete"}
    </span>
  );
}

function CaseName({ item }: { item: AnalysisSummary }) {
  return (
    <span className="flex flex-col">
      <span className={item.case_number ? "font-semibold" : "font-medium text-muted"}>{item.case_number ?? "No case number"}</span>
      <span className="font-mono text-[0.6875rem] text-muted">{item.id.slice(0, 8)}</span>
    </span>
  );
}

function Empty() {
  return (
    <div className="flex flex-col items-center gap-4 rounded-2xl border border-line bg-white px-6 py-20 text-center">
      <span className="grid size-14 place-items-center rounded-full bg-brand-mint" aria-hidden="true">
        <svg viewBox="0 0 24 24" className="size-6" fill="none" stroke="#16a34a" strokeWidth="1.8" strokeLinecap="round">
          <rect x="5" y="3" width="14" height="18" rx="2" />
          <path d="M9 8h6M9 12h6M9 16h4" />
        </svg>
      </span>
      <h2 className="font-serif text-3xl text-brand-green italic">No scans yet</h2>
      <p className="text-muted">Your scans will show up here once you run your first screening.</p>
      <Link href="/scan" className="label rounded-lg bg-brand-green px-6 py-3.5 font-bold text-white transition hover:bg-brand-green-deep">
        Start a new scan
      </Link>
    </div>
  );
}

const pageButton = "label rounded-lg border border-line bg-white px-4 py-2.5 font-bold text-brand-green-deep transition hover:bg-brand-mint";

/** The signed-in user's scans, newest first, eight per page. The page number lives in the URL so back and forward work. */
export function HistoryTable() {
  const api = useApi();
  const params = useSearchParams();
  const requested = Number(params.get("page"));
  const page = Number.isInteger(requested) && requested > 0 ? requested : 1;
  const [state, setState] = useState<State | null>(null);
  const [attempt, setAttempt] = useState(0);
  const key = `${page}:${attempt}`;

  useEffect(() => {
    const controller = new AbortController();
    api<AnalysisPage>(`/analyses?limit=${PAGE}&offset=${(page - 1) * PAGE}`, { signal: controller.signal })
      .then((result) => setState({ key, page: result }))
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setState({ key, error: error instanceof ApiError ? error.message : "Your scans could not be loaded." });
      });
    return () => controller.abort();
  }, [api, page, key]);

  const current = state?.key === key ? state : null;

  if (!current) {
    return (
      <div className="flex flex-col gap-2 rounded-2xl border border-line bg-white p-5" aria-busy="true" aria-label="Loading your scans">
        {Array.from({ length: 5 }, (_, i) => (
          <span key={i} className="h-12 animate-pulse rounded-lg bg-page motion-reduce:animate-none" />
        ))}
      </div>
    );
  }
  if ("error" in current) {
    return (
      <div className="flex flex-col items-start gap-3 rounded-2xl border border-line bg-white p-8">
        <p className="text-band-likely">{current.error}</p>
        <button type="button" onClick={() => setAttempt((n) => n + 1)} className={pageButton}>
          Try again
        </button>
      </div>
    );
  }

  const { items, total } = current.page;
  if (total === 0) return <Empty />;
  if (items.length === 0) {
    return (
      <div className="flex flex-col items-start gap-3 rounded-2xl border border-line bg-white p-8">
        <p className="text-muted">There are no scans on page {page}.</p>
        <Link href="/history" className={pageButton}>
          Go to the first page
        </Link>
      </div>
    );
  }

  const first = (page - 1) * PAGE + 1;
  const last = first + items.length - 1;
  const hasNext = last < total;

  return (
    <div className="flex flex-col gap-4">
      <div className="overflow-hidden rounded-2xl border border-line bg-white">
        <table className="hidden w-full text-left md:table">
          <thead>
            <tr className="label border-b border-line text-[0.5625rem] text-muted">
              <th scope="col" className="px-6 py-4 font-normal">
                Case
              </th>
              <th scope="col" className="px-6 py-4 font-normal">
                Date
              </th>
              <th scope="col" className="px-6 py-4 font-normal">
                Flagged findings
              </th>
              <th scope="col" className="px-6 py-4 font-normal">
                Status
              </th>
              <th scope="col" className="px-6 py-4">
                <span className="sr-only">Open</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {items.map((item) => (
              <tr key={item.id} className="border-b border-line transition last:border-b-0 hover:bg-brand-mint/60">
                <td className="px-6 py-4 align-middle">
                  <CaseName item={item} />
                </td>
                <td className="px-6 py-4 align-middle whitespace-nowrap">
                  <span className="block text-sm font-medium">{day(item.created_at)}</span>
                  <span className="block text-xs text-muted">{time(item.created_at)}</span>
                </td>
                <td className="px-6 py-4 align-middle">
                  <Flagged item={item} />
                </td>
                <td className="px-6 py-4 align-middle whitespace-nowrap">
                  <Status item={item} />
                </td>
                <td className="px-6 py-4 text-right align-middle">
                  <Link
                    href={`/results/${item.id}`}
                    className="text-sm font-semibold whitespace-nowrap text-brand-green hover:text-brand-green-deep"
                    aria-label={`Open ${item.case_number ?? `scan ${item.id.slice(0, 8)}`}`}
                  >
                    Open ›
                  </Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>

        <ul className="flex flex-col md:hidden">
          {items.map((item) => (
            <li key={item.id} className="border-b border-line last:border-b-0">
              <Link href={`/results/${item.id}`} className="flex flex-col gap-3 px-5 py-4 transition hover:bg-brand-mint/60">
                <span className="flex items-start justify-between gap-3">
                  <CaseName item={item} />
                  <span className="text-right text-xs text-muted">
                    {day(item.created_at)}
                    <br />
                    {time(item.created_at)}
                  </span>
                </span>
                <Flagged item={item} />
                <span className="flex items-center justify-between">
                  <Status item={item} />
                  <span className="text-sm font-semibold text-brand-green">Open ›</span>
                </span>
              </Link>
            </li>
          ))}
        </ul>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-sm text-muted">
          Showing {first} to {last} of {total} {total === 1 ? "scan" : "scans"}
        </p>
        <nav aria-label="Pages" className="flex gap-2">
          {page > 1 ? (
            <Link href={page === 2 ? "/history" : `/history?page=${page - 1}`} className={pageButton}>
              Previous
            </Link>
          ) : (
            <span className={`${pageButton} pointer-events-none opacity-40`} aria-disabled="true">
              Previous
            </span>
          )}
          {hasNext ? (
            <Link href={`/history?page=${page + 1}`} className={pageButton}>
              Next
            </Link>
          ) : (
            <span className={`${pageButton} pointer-events-none opacity-40`} aria-disabled="true">
              Next
            </span>
          )}
        </nav>
      </div>

      <p className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <Chip finding={{ finding: "x", display_name: "Finding", band: "likely" }} />
        <Chip finding={{ finding: "y", display_name: "Finding", band: "possible" }} />
        Only likely and possible findings are listed here. Open a scan to see all 15.
      </p>
    </div>
  );
}