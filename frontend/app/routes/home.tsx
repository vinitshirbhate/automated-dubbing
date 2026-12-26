import { useEffect, useState, type FormEvent } from "react";
import { ApiError, downloadDub, getDub, submitDub, type DubJob } from "../api";
import { CueEditor } from "../cue-editor";

const jobKey = "video-dubbing.last-job";
const stages = [
  ["Preflight", "Check tools and models"],
  ["Download", "Download video"],
  ["Extract", "Extract audio"],
  ["Whisper translation", "Translate to English"],
  ["Phrases", "Plan speech timing"],
  ["Dubbing", "Generate English speech"],
  ["Assembly", "Assemble soundtrack"],
  ["Export and validation", "Export and verify"],
] as const;

export function meta() {
  return [
    { title: "Video Dubbing Studio" },
    { name: "description", content: "Dub a YouTube video into English." },
  ];
}

function remember(id: string | null) {
  try {
    if (id) localStorage.setItem(jobKey, id);
    else localStorage.removeItem(jobKey);
  } catch {
    // The session can continue without browser storage.
  }
}

function JobStatus({ job, connection }: { job: DubJob | null; connection: string }) {
  const stageIndex = stages.findIndex(([key]) => key === job?.stage);
  const total = job?.total ?? 0;
  const completed = job?.completed;
  const measured = job?.status === "running" && completed != null && total > 0;
  const percent = measured
    ? Math.round(Math.min(100, Math.max(0, 100 * completed / total)))
    : 0;
  const badge = !job ? "Ready" : {
    queued: "Queued", running: "Running", complete: "Complete", failed: "Failed", needs_review: "Needs review",
  }[job.status];
  const title = job?.status === "complete" ? "Your dub is ready"
    : job?.status === "needs_review" ? "Some cues need review"
    : job?.status === "failed" ? "Dubbing stopped"
    : job?.status === "queued" ? "Waiting to start"
    : job?.status === "running" ? (stages[stageIndex]?.[1] ?? "Starting the pipeline")
    : "Waiting for a link";
  return (
    <section className="panel status-panel" aria-labelledby="status-heading">
      <div className="panel-heading">
        <h2 id="status-heading">Job status</h2>
        <span className={`badge ${job?.status ?? "ready"}`}>{badge}</span>
      </div>
      <div className="status-summary" aria-live="polite">
        <h3>{title}</h3>
        <p>{job?.error || connection || job?.detail || (
          job?.status === "complete" ? "The export passed verification." :
          job?.status === "queued" ? "This job will start when a worker is available." :
          job?.status === "needs_review" ? "Review the flagged cues below to continue." :
          job ? "Checking for updates…" : "Your dubbing progress will appear here."
        )}</p>
      </div>
      {measured && (
        <div className="progress-line">
          <progress value={percent} max={100} aria-label="Current stage progress" />
          <span>{percent}%</span>
        </div>
      )}
      <ol className="stages" aria-label="Dubbing stages">
        {stages.map(([key, label], index) => {
          const done = job?.status === "complete" || (stageIndex > index);
          const current = index === stageIndex && job?.status !== "complete";
          return (
            <li key={key} className={done ? "done" : current ? "current" : ""}
                aria-current={current ? "step" : undefined}>
              <span className="stage-dot" aria-hidden="true">{done ? "✓" : ""}</span>
              {label}
            </li>
          );
        })}
      </ol>
      {job?.status === "complete" && job.output_url && (
        <a className="download" href={downloadDub(job.id)}>Download English dub <span aria-hidden="true">↓</span></a>
      )}
    </section>
  );
}

export default function Home() {
  const [url, setUrl] = useState("");
  const [resume, setResume] = useState(false);
  const [job, setJob] = useState<DubJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [connection, setConnection] = useState("");
  const activeId = job && (job.status === "queued" || job.status === "running") ? job.id : null;
  const needsReview = job?.status === "needs_review";
  const busy = submitting || !!activeId || needsReview;

  useEffect(() => {
    try {
      const id = localStorage.getItem(jobKey);
      if (id) setJob({ id, status: "queued" });
    } catch {
      // Browser storage is optional.
    }
  }, []);

  useEffect(() => {
    if (!activeId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll(id: string) {
      let nextDelay = 1500;
      try {
        const state = await getDub(id, controller.signal);
        if (controller.signal.aborted) return;
        setJob(state);
        setConnection("");
        if (state.status !== "queued" && state.status !== "running") return;
      } catch (error) {
        if (controller.signal.aborted) return;
        if (error instanceof ApiError && (error.status === 404 || error.status === 422)) {
          remember(null);
          setJob(null);
          setConnection("");
          setError("This job is no longer available. Submit the link again to create a new job.");
          return;
        }
        setConnection("Couldn't check for updates. Retrying automatically.");
        nextDelay = 3000;
      }
      timer = setTimeout(() => void poll(id), nextDelay);
    }
    void poll(activeId);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [activeId]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setSubmitting(true);
    setError("");
    try {
      const state = await submitDub(url.trim(), resume);
      remember(state.id);
      setConnection("");
      setJob(state);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Couldn't submit the job.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="shell">
      <header className="masthead">
        <div className="brand"><span className="brand-mark" aria-hidden="true"><i /><i /><i /><i /></span> Dubbing Studio</div>
        <span className="language">English output</span>
      </header>
      <div className="intro">
        <h1>Dub a video<br className="desktop-break" /> into English<span>.</span></h1>
        <p>Paste a YouTube link to translate the speech and export a new soundtrack with the original video.</p>
      </div>
      <div className="workspace">
        <section className="panel input-panel" aria-labelledby="input-heading">
          <h2 id="input-heading">New dub</h2>
          <form onSubmit={submit}>
            <label htmlFor="url">YouTube link</label>
            <input id="url" name="url" type="url" required maxLength={2048}
              placeholder="https://youtu.be/…" value={url}
              onChange={(event) => setUrl(event.target.value)}
              disabled={busy} />
            <label className="checkbox">
              <input type="checkbox" checked={resume}
                onChange={(event) => setResume(event.target.checked)}
                disabled={busy} />
              Reuse saved work for this video
            </label>
            <button type="submit" disabled={busy}>
              {submitting ? "Submitting…" : needsReview ? "Review needed" : activeId ? "Job in progress" : "Start dubbing"}
              <span aria-hidden="true">↗</span>
            </button>
            {error && <p className="error" role="alert">{error}</p>}
          </form>
        </section>
        <JobStatus job={job} connection={connection} />
      </div>
      {job && needsReview && (
        <CueEditor key={job.id} job={job} onResume={setJob} onReset={() => {
          remember(null);
          setJob(null);
          setError("");
          setConnection("");
        }} />
      )}
    </main>
  );
}
