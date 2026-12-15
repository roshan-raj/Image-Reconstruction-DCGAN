import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as tf from "@tensorflow/tfjs-core";
import "@tensorflow/tfjs-backend-webgl"; // runs the maths on the graphics card
import PixelCanvas from "./components/PixelCanvas";
import { imageFileTo28 } from "./lib/imageFile";
import {
  complete, holeScore, httpLoader, IMG, loadModels, makeMask, PIXELS, toModelRange,
  type MaskType, type Models,
} from "./lib/inpaint";

const GITHUB = "https://github.com/roshan-raj/Image-Reconstruction-DCGAN";

const DATASETS = {
  mnist: { label: "Digits", folder: "models/mnist/" },
  fashion_mnist: { label: "Clothes", folder: "models/fashion_mnist/" },
} as const;
type Dataset = keyof typeof DATASETS;

const PRESETS: { kind: MaskType; label: string; fraction?: number }[] = [
  { kind: "center", label: "Middle" },
  { kind: "left", label: "Left half" },
  { kind: "bottom", label: "Bottom half" },
  { kind: "random", label: "Random dots" },
  { kind: "lines", label: "Every other line" },
];

const THUMBS_PER_PAGE = 16;

/** Fill the holes with the average of the visible pixels: the plain baseline we compare against. */
function greyFill(image: Float32Array, mask: Float32Array) {
  let sum = 0;
  let n = 0;
  for (let i = 0; i < PIXELS; i++) if (mask[i] === 1) (sum += image[i]), n++;
  const mean = n ? sum / n : 0;
  return image.map((v, i) => (mask[i] === 1 ? v : mean));
}

export default function App() {
  const [dataset, setDataset] = useState<Dataset>("mnist");
  const [models, setModels] = useState<Models | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const cache = useRef(new Map<Dataset, Models>());

  // Load each model once, the first time it's picked. WebGL runs on the graphics card; the CPU is the fallback.
  useEffect(() => {
    let cancelled = false;
    setModels(cache.current.get(dataset) ?? null);
    setLoadError(null);
    (async () => {
      if (cache.current.has(dataset)) return;
      try {
        if (!(await tf.setBackend("webgl"))) await tf.setBackend("cpu");
        await tf.ready();
        const m = await loadModels(httpLoader(DATASETS[dataset].folder));
        cache.current.set(dataset, m);
        if (!cancelled) setModels(m);
      } catch (e) {
        if (!cancelled) setLoadError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [dataset]);

  return (
    <main className="mx-auto max-w-[1100px] px-5 py-8 lg:px-8 lg:py-12">
      <Header />
      <div className="mt-8 flex flex-wrap items-center gap-3">
        <span className="tape px-2 py-0.5 text-[15px]" style={{ "--tilt": "-1.5deg" } as React.CSSProperties}>
          Model
        </span>
        {(Object.keys(DATASETS) as Dataset[]).map((d) => (
          <button
            key={d}
            onClick={() => setDataset(d)}
            aria-pressed={dataset === d}
            className="rounded-md border border-rule-strong px-3 py-1.5 text-[14px] text-body transition-colors hover:border-dim aria-pressed:border-tape aria-pressed:bg-tape aria-pressed:text-tape-ink"
          >
            {DATASETS[d].label}
          </button>
        ))}
      </div>
      {loadError ? (
        <p className="mt-6 text-hole">Couldn't load the model ({loadError}). Reload the page to try again.</p>
      ) : models ? (
        <Workbench key={dataset} models={models} dataset={dataset} />
      ) : (
        <p className="mt-6 text-dim">Loading the {DATASETS[dataset].label.toLowerCase()} model (about 5 MB)…</p>
      )}
      <HowItWorks />
      <footer className="mt-14 border-t border-rule pt-5 text-[13px] text-dim">
        Everything runs in your browser with TensorFlow.js; no picture leaves your device. Code, training scripts and docs
        are on{" "}
        <a className="text-body underline decoration-rule-strong underline-offset-4 hover:text-ink" href={GITHUB}>
          GitHub
        </a>
        .
      </footer>
    </main>
  );
}

function Header() {
  return (
    <header>
      <h1 className="text-[32px] font-bold tracking-tight lg:text-[40px]">Image Reconstruction</h1>
      <p className="mt-2 max-w-[62ch] text-[16px] leading-relaxed text-body">
        Hide part of a picture and a small neural network, a DCGAN, fills it back in. It has never seen this picture;
        it only learned what digits and clothes usually look like.
      </p>
    </header>
  );
}

export function Workbench({ models, dataset }: { models: Models; dataset: Dataset }) {
  const [page, setPage] = useState(0);
  const [original, setOriginal] = useState<Float32Array>(() => toModelRange(models.samples.slice(0, PIXELS)));
  const [picked, setPicked] = useState<number | "upload">(0);
  const [mask, setMask] = useState<Float32Array>(() => makeMask("center"));
  const [preset, setPreset] = useState<MaskType | "custom">("center");
  const [brush, setBrush] = useState<"hide" | "show">("hide");
  const [iters, setIters] = useState(600);
  const [restarts, setRestarts] = useState(8);
  const [running, setRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState<Float32Array | null>(null);
  const [generated, setGenerated] = useState<Float32Array | null>(null);
  const stop = useRef(false);
  const runId = useRef(0);
  const seed = useRef(0);

  const sampleCount = models.samples.length / PIXELS;
  const pages = Math.ceil(sampleCount / THUMBS_PER_PAGE);
  const thumbs = useMemo(
    () =>
      Array.from({ length: THUMBS_PER_PAGE }, (_, i) => page * THUMBS_PER_PAGE + i)
        .filter((i) => i < sampleCount)
        .map((i) => ({ i, image: toModelRange(models.samples.slice(i * PIXELS, (i + 1) * PIXELS)) })),
    [models, page, sampleCount],
  );

  // Any change to the picture or the holes makes the old answer stale.
  const clearResult = () => {
    stop.current = true;
    runId.current += 1; // a search still running for the old picture will be ignored
    setResult(null);
    setGenerated(null);
    setProgress(0);
  };
  useEffect(() => () => void (stop.current = true), []); // stop if the page section goes away

  const pickSample = (i: number, image: Float32Array) => {
    clearResult();
    setPicked(i);
    setOriginal(image);
  };
  const pickPreset = (kind: MaskType) => {
    clearResult();
    setPreset(kind);
    seed.current += 1; // new random dots each time
    setMask(makeMask(kind, undefined, seed.current));
  };

  // The brush covers a 3x3 block so a stroke is easy to see.
  const paint = useCallback(
    (index: number) => {
      const cx = index % IMG;
      const cy = Math.floor(index / IMG);
      setMask((old) => {
        const next = old.slice();
        for (let dy = -1; dy <= 1; dy++)
          for (let dx = -1; dx <= 1; dx++) {
            const x = cx + dx;
            const y = cy + dy;
            if (x >= 0 && x < IMG && y >= 0 && y < IMG) next[y * IMG + x] = brush === "hide" ? 0 : 1;
          }
        return next;
      });
      setPreset("custom");
      clearResult();
    },
    [brush],
  );

  const run = async () => {
    stop.current = false;
    const id = ++runId.current;
    const current = () => runId.current === id;
    setRunning(true);
    setResult(null);
    setGenerated(null);
    try {
      const out = await complete(models, original, mask, {
        iters,
        restarts,
        seed: Math.floor(Math.random() * 1e6),
        shouldStop: () => stop.current,
        onProgress: (step, total, preview) => {
          if (!current()) return;
          setProgress(step / total);
          setResult(preview);
        },
      });
      if (current()) {
        // Also reached after Stop: show the best answer found so far.
        setResult(out.completed);
        setGenerated(out.generated);
        setProgress(out.steps / iters);
      }
    } finally {
      setRunning(false);
    }
  };

  const hidden = mask.reduce((n, v) => n + (v === 0 ? 1 : 0), 0);
  const score = result && generated && hidden > 0 ? holeScore(result, original, mask) : null;
  const baseline = score ? holeScore(greyFill(original, mask), original, mask) : null;

  const onUpload = async (file: File | undefined) => {
    if (!file) return;
    clearResult();
    setOriginal(await imageFileTo28(file));
    setPicked("upload");
  };

  return (
    <section className="mt-6 grid gap-8 lg:grid-cols-[360px_1fr]">
      {/* Left: choose a picture and the part to hide */}
      <div className="space-y-6">
        <Panel title="1. Pick a picture" tilt="1deg">
          <div className="grid grid-cols-8 gap-1.5">
            {thumbs.map(({ i, image }) => (
              <button
                key={i}
                onClick={() => pickSample(i, image)}
                aria-pressed={picked === i}
                aria-label={`Test picture ${i + 1}`}
                className="rounded-[5px] ring-tape transition-opacity hover:opacity-80 aria-pressed:ring-2"
              >
                <PixelCanvas image={image} label={`Test picture ${i + 1}`} />
              </button>
            ))}
          </div>
          <div className="mt-3 flex items-center justify-between text-[13px] text-dim">
            <button className="hover:text-ink" onClick={() => setPage((p) => (p + 1) % pages)}>
              Show other pictures ({page + 1}/{pages})
            </button>
            <label className="cursor-pointer hover:text-ink">
              {dataset === "mnist" ? "Or use your own digit" : "Or use your own picture"}
              <input type="file" accept="image/*" className="sr-only" onChange={(e) => onUpload(e.target.files?.[0])} />
            </label>
          </div>
        </Panel>

        <Panel title="2. Hide part of it" tilt="-1deg">
          <div className="flex flex-wrap gap-1.5">
            {PRESETS.map((p) => (
              <Chip key={p.kind} on={preset === p.kind} onClick={() => pickPreset(p.kind)}>
                {p.label}
              </Chip>
            ))}
          </div>
          <p className="mt-3 text-[13px] leading-relaxed text-dim">
            Or paint on the picture on the right:{" "}
            <Chip small on={brush === "hide"} onClick={() => setBrush("hide")}>
              hide
            </Chip>{" "}
            <Chip small on={brush === "show"} onClick={() => setBrush("show")}>
              show
            </Chip>
          </p>
        </Panel>

        <Panel title="3. Search settings" tilt="0.6deg">
          <Slider label="Search steps" value={iters} min={100} max={1500} step={100} onChange={setIters} disabled={running}
            hint="More steps usually give a closer match but take longer." />
          <Slider label="Fresh starts" value={restarts} min={1} max={16} step={1} onChange={setRestarts} disabled={running}
            hint="Tries this many guesses side by side and keeps the best one." />
        </Panel>
      </div>

      {/* Right: the three pictures and the button */}
      <div>
        <div className="grid grid-cols-3 gap-4">
          <Tile title="With holes" note={`${hidden} of ${PIXELS} pixels hidden`}>
            <PixelCanvas image={original} mask={mask} label="Picture with the hidden part in orange; paint here to change it" onPaint={running ? undefined : paint} />
          </Tile>
          <Tile title="Filled in" note={running ? `searching… ${Math.round(progress * 100)}%` : result ? "done" : "waiting"}>
            <PixelCanvas image={result} label="The model's reconstruction" />
          </Tile>
          <Tile title="Original" note="for comparison">
            <PixelCanvas image={original} label="The original picture" />
          </Tile>
        </div>

        <div className="mt-5 flex flex-wrap items-center gap-4">
          {running ? (
            <button onClick={() => (stop.current = true)} className="rounded-md border border-tape px-5 py-2 text-[15px] font-semibold text-tape">
              Stop
            </button>
          ) : (
            <button
              onClick={run}
              disabled={hidden === 0}
              className="rounded-md bg-tape px-5 py-2 text-[15px] font-semibold text-tape-ink transition-opacity hover:opacity-90 disabled:opacity-40"
            >
              Fill in the hidden part
            </button>
          )}
          <div className="h-1.5 min-w-32 flex-1 overflow-hidden rounded-full bg-rule" aria-hidden>
            <div className="h-full bg-tape transition-[width] duration-200" style={{ width: `${progress * 100}%` }} />
          </div>
        </div>

        {score && baseline && (
          <p className="mt-4 text-[14px] leading-relaxed text-body">
            Match on the hidden pixels: <b className="text-good">{score.psnr.toFixed(1)} dB</b> for the model, versus{" "}
            {baseline.psnr.toFixed(1)} dB for a plain grey fill. Higher means closer to the original.
          </p>
        )}
        {generated && (
          <details className="mt-4 text-[13px] text-dim">
            <summary className="cursor-pointer hover:text-ink">See the model's whole picture</summary>
            <div className="mt-3 w-28">
              <PixelCanvas image={generated} label="The whole image the generator drew" />
            </div>
            <p className="mt-2 max-w-[60ch]">
              This is everything the generator drew. The result above keeps your visible pixels and only takes the hidden
              ones from here.
            </p>
          </details>
        )}
      </div>
    </section>
  );
}

function Panel({ title, tilt, children }: { title: string; tilt: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-rule bg-desk p-4">
      <h2 className="tape mb-3 inline-block px-2 py-0.5 text-[16px]" style={{ "--tilt": tilt } as React.CSSProperties}>
        {title}
      </h2>
      {children}
    </div>
  );
}

function Chip({ on, onClick, small, children }: { on: boolean; onClick: () => void; small?: boolean; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      aria-pressed={on}
      className={`rounded-md border border-rule-strong text-body transition-colors hover:border-dim aria-pressed:border-tape aria-pressed:bg-tape aria-pressed:text-tape-ink ${small ? "px-2 py-0.5 text-[12px]" : "px-2.5 py-1 text-[13px]"}`}
    >
      {children}
    </button>
  );
}

function Slider(props: {
  label: string; value: number; min: number; max: number; step: number; hint: string;
  disabled: boolean; onChange: (v: number) => void;
}) {
  return (
    <label className="mb-3 block last:mb-0">
      <span className="flex justify-between text-[14px] text-body">
        {props.label} <span className="text-ink">{props.value}</span>
      </span>
      <input
        type="range" className="mt-1 w-full" min={props.min} max={props.max} step={props.step} value={props.value}
        disabled={props.disabled} onChange={(e) => props.onChange(Number(e.target.value))}
      />
      <span className="text-[12px] text-dim">{props.hint}</span>
    </label>
  );
}

function Tile({ title, note, children }: { title: string; note: string; children: React.ReactNode }) {
  return (
    <figure>
      {children}
      <figcaption className="mt-2 text-[14px] text-ink">
        {title}
        <span className="block text-[12px] text-dim">{note}</span>
      </figcaption>
    </figure>
  );
}

function HowItWorks() {
  const steps = [
    ["Learn", "A generator learned to draw digits (or clothes) from 100 random numbers, while a second network, the discriminator, learned to spot fakes. Each made the other better."],
    ["Search", "To fill a hole, we search for the 100 numbers whose drawing matches the pixels you can still see and that the discriminator thinks look real."],
    ["Blend", "We keep your visible pixels exactly and take only the hidden ones from the generator's drawing."],
  ];
  return (
    <section className="mt-14">
      <h2 className="text-[22px] font-semibold">How it works</h2>
      <ol className="mt-4 grid gap-4 md:grid-cols-3">
        {steps.map(([t, body], i) => (
          <li key={t} className="rounded-lg border border-rule bg-desk p-4">
            <span className="tape inline-block px-2 py-0.5 text-[15px]" style={{ "--tilt": `${i % 2 ? 1 : -1}deg` } as React.CSSProperties}>
              {i + 1}. {t}
            </span>
            <p className="mt-3 text-[14px] leading-relaxed text-body">{body}</p>
          </li>
        ))}
      </ol>
      <p className="mt-4 max-w-[70ch] text-[13px] leading-relaxed text-dim">
        Based on Yeh et al., "Semantic Image Inpainting with Deep Generative Models" (CVPR 2017). The models are small and
        were trained on the MNIST and Fashion-MNIST datasets, so they only know 28 by 28 grey pictures of those kinds.
      </p>
    </section>
  );
}
