import Image from "next/image";
import Link from "next/link";

const STATS = [
  { value: "15", label: "Findings screened" },
  { value: "2", label: "Models, TB and NIH" },
  { value: "3", label: "Bands: likely, possible, unlikely" },
  { value: "0", label: "Patient names stored" },
];

const STEPS = [
  { title: "Upload", text: "Add a frontal chest X-ray. Case details are optional and picked from fixed lists." },
  { title: "Screen", text: "Two models score 15 findings and place each one as likely, possible or unlikely." },
  { title: "Explain", text: "Occlusion heatmaps show which parts of the image moved each flagged score." },
  { title: "Report", text: "Read a short summary, download the PDF report and keep the full audit record." },
];

const NIH_FINDINGS = [
  "Atelectasis",
  "Cardiomegaly",
  "Effusion",
  "Infiltration",
  "Mass",
  "Nodule",
  "Pneumonia",
  "Pneumothorax",
  "Consolidation",
  "Edema",
  "Emphysema",
  "Fibrosis",
  "Pleural thickening",
  "Hernia",
];

const SAFEGUARDS = [
  { title: "No patient identity", text: "Only a case number you choose. Names, IDs and free-text notes are never asked for." },
  { title: "Shown, never mixed", text: "Symptoms and risk factors sit next to the model scores. They never change them and are never sent to the AI." },
  {
    title: "Checked writing",
    text: "Every written summary is checked for invented numbers and diagnosis language. If it fails, a plain template is used.",
  },
  { title: "Yours alone", text: "Each scan belongs to the account that ran it. You can download its full record or delete it at any time." },
];

const primary = "label rounded-lg bg-brand-green px-7 py-4 font-bold text-white transition hover:bg-brand-green-deep";

export default function Home() {
  return (
    <main className="flex flex-col">
      {/* The page colour behind the artwork lets its white background blend away instead of showing as a pale oval. */}
      <section className="relative overflow-hidden bg-page">
        <div className="mx-auto grid max-w-[66rem] items-center gap-10 px-9 pt-36 pb-20 md:grid-cols-[1.35fr_1fr]">
          <div className="relative z-10 flex flex-col gap-6">
            <p className="label text-brand-green">Explainable chest X-ray screening</p>
            <h1 className="font-serif text-5xl leading-[1.08] text-brand-green italic lg:text-[3.25rem]">
              Read the X-ray.
              <br />
              See why it was flagged.
            </h1>
            <p className="max-w-xl text-lg leading-relaxed text-muted">
              PNEUMYST screens a chest X-ray for tuberculosis and 14 other findings, shows which parts of the image drove each result,
              and writes a short summary you can check against it.
            </p>
            <div className="flex flex-wrap gap-3">
              <Link href="/scan" className={primary}>
                Start a new scan
              </Link>
              <Link
                href="/#how-it-works"
                className="label rounded-lg border border-brand-green px-7 py-4 font-bold text-brand-green-deep transition hover:bg-brand-mint"
              >
                How it works
              </Link>
            </div>
            <p className="text-sm text-muted">Research prototype. Not a diagnosis and not for clinical use.</p>
          </div>
          <Image
            src="/lung-artwork.png"
            alt=""
            width={1536}
            height={1024}
            priority
            className="pointer-events-none w-full mask-[radial-gradient(ellipse_at_center,black_50%,transparent_72%)] mix-blend-multiply select-none md:scale-125"
          />
        </div>
      </section>

      <section aria-label="At a glance" className="border-y border-line bg-white">
        <dl className="mx-auto grid max-w-[66rem] grid-cols-2 gap-6 px-9 py-8 md:grid-cols-4">
          {STATS.map((stat) => (
            <div key={stat.label} className="flex flex-col gap-1">
              <dt className="label order-2 text-[0.5625rem] text-muted">{stat.label}</dt>
              <dd className="order-1 font-serif text-3xl text-brand-green italic">{stat.value}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section id="how-it-works" aria-labelledby="how-title" className="relative scroll-mt-24 overflow-hidden">
        <Image
          src="/lung-artwork.png"
          alt=""
          width={1536}
          height={1024}
          className="pointer-events-none absolute -right-24 -bottom-24 hidden w-[36rem] opacity-25 mix-blend-multiply select-none md:block"
        />
        <div className="relative mx-auto flex max-w-[66rem] flex-col gap-10 px-9 py-20">
          <div className="flex max-w-xl flex-col gap-3">
            <p className="label text-brand-green">How it works</p>
            <h2 id="how-title" className="font-serif text-4xl text-brand-green italic">
              From upload to report in four steps
            </h2>
            <p className="text-muted">Each step is recorded, so you can always see what the model did and what it did not do.</p>
          </div>
          <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((step, i) => (
              <li key={step.title} className="flex flex-col gap-2 rounded-2xl border border-line bg-white/90 p-6 backdrop-blur-sm">
                <span className="label text-[0.625rem] text-brand-green">Step {String(i + 1).padStart(2, "0")}</span>
                <h3 className="font-serif text-2xl text-brand-green italic">{step.title}</h3>
                <p className="text-sm leading-relaxed text-muted">{step.text}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section aria-labelledby="findings-title" className="bg-white">
        <div className="mx-auto flex max-w-[66rem] flex-col gap-10 px-9 py-20">
          <div className="flex max-w-xl flex-col gap-3">
            <p className="label text-brand-green">What it screens for</p>
            <h2 id="findings-title" className="font-serif text-4xl text-brand-green italic">
              Fifteen findings, one image
            </h2>
            <p className="text-muted">A dedicated tuberculosis model runs next to a 14-finding model trained on the NIH ChestX-ray14 set.</p>
          </div>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
            <li className="flex flex-col gap-1 rounded-xl bg-brand-green p-4 text-white">
              <span className="label text-[0.5rem] text-white/80">TB model</span>
              <span className="font-semibold">Tuberculosis</span>
            </li>
            {NIH_FINDINGS.map((name) => (
              <li key={name} className="flex flex-col gap-1 rounded-xl border border-line bg-page p-4">
                <span className="label text-[0.5rem] text-muted">NIH model</span>
                <span className="font-semibold">{name}</span>
              </li>
            ))}
          </ul>
          <p className="text-sm text-muted">
            Hernia is scored but not placed in a band: there were too few validation cases to set reliable thresholds.
          </p>
        </div>
      </section>

      <section id="privacy" aria-labelledby="privacy-title" className="scroll-mt-24 bg-brand-green text-white">
        <div className="mx-auto flex max-w-[66rem] flex-col gap-10 px-9 py-20">
          <div className="flex max-w-xl flex-col gap-3">
            <p className="label text-white/80">Built to be careful</p>
            <h2 id="privacy-title" className="font-serif text-4xl italic">
              Help with reading, never a verdict
            </h2>
          </div>
          <ul className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {SAFEGUARDS.map((item) => (
              <li key={item.title} className="flex flex-col gap-2 rounded-2xl border border-white/25 bg-white/10 p-6">
                <h3 className="font-serif text-xl italic">{item.title}</h3>
                <p className="text-sm leading-relaxed text-white/85">{item.text}</p>
              </li>
            ))}
          </ul>
          <p className="max-w-3xl text-sm leading-relaxed text-white/85">
            PNEUMYST is a research prototype. It has not been clinically validated, and every result must be read by a qualified clinician
            together with the image and the patient’s history.
          </p>
        </div>
      </section>

      <section aria-labelledby="cta-title">
        <div className="mx-auto flex max-w-[66rem] flex-col items-start justify-between gap-6 px-9 py-16 md:flex-row md:items-center">
          <div className="flex flex-col gap-2">
            <h2 id="cta-title" className="font-serif text-3xl text-brand-green italic">
              Try it on a chest X-ray
            </h2>
            <p className="text-muted">Sign in, upload one image and get the result in seconds.</p>
          </div>
          <Link href="/scan" className={primary}>
            Start a new scan
          </Link>
        </div>
      </section>
    </main>
  );
}