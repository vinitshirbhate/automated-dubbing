import { useEffect, useState, type FormEvent } from "react";
import { ApiError, getReview, resumeDub, reviewAudio, type CueReview, type DubJob } from "./api";

function timestamp(ms: number) {
  const seconds = Math.floor(ms / 1000);
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor(seconds / 60) % 60;
  const rest = String(seconds % 60).padStart(2, "0");
  return hours ? `${hours}:${String(minutes).padStart(2, "0")}:${rest}` : `${minutes}:${rest}`;
}

export function CueEditor({ job, onResume, onReset }: {
  job: DubJob;
  onResume: (state: DubJob) => void;
  onReset: () => void;
}) {
  const [review, setReview] = useState<CueReview | null>(null);
  const [changes, setChanges] = useState<Record<string, string>>({});
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [reload, setReload] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setReview(null);
    setError("");
    void getReview(job.id, controller.signal).then(
      (draft) => { if (!controller.signal.aborted) setReview(draft); },
      (error: unknown) => {
        if (!controller.signal.aborted) setError(error instanceof Error ? error.message : "Couldn't load review cues.");
      },
    );
    return () => controller.abort();
  }, [job.id, reload]);

  const edits = Object.fromEntries((review?.cues ?? []).flatMap((cue) => {
    const text = changes[cue.id]?.trim();
    return cue.editable && text && text !== cue.english_text ? [[cue.id, text]] : [];
  }));
  const changed = Object.keys(edits).length;

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!review || !changed || saving) return;
    setSaving(true);
    setError("");
    try {
      onResume(await resumeDub(job.id, review.revision, edits));
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        setChanges({});
        setReload((value) => value + 1);
      } else {
        setError(error instanceof Error ? error.message : "Couldn't save the edits.");
      }
    } finally {
      setSaving(false);
    }
  }

  return (
    <section className="panel cue-editor" aria-labelledby="cue-heading">
      <h2 id="cue-heading">Review flagged cues</h2>
      <p>Listen to the draft, then shorten the wording to fit the time budget.</p>
      {error && <p className="error" role="alert">{error}</p>}
      {!review ? (
        error ? <button type="button" className="secondary" onClick={() => setReload((value) => value + 1)}>Reload cues</button>
          : <p role="status">Loading cues…</p>
      ) : (
        <form onSubmit={save}>
          <div className="cue-list">
            {review.cues.map((cue) => (
              <article className="cue" key={cue.id}>
                <div className="cue-meta">
                  <strong><time dateTime={`PT${cue.start_ms / 1000}S`}>{timestamp(cue.start_ms)}</time> · {cue.id}</strong>
                  <span>Draft {(cue.audio_ms / 1000).toFixed(2)} s · Budget {(cue.window_ms / 1000).toFixed(2)} s</span>
                </div>
                {cue.editable ? (
                  <label>
                    English wording
                    <textarea rows={2} maxLength={2000} required disabled={saving}
                      value={changes[cue.id] ?? cue.english_text}
                      onChange={(event) => setChanges((values) => ({ ...values, [cue.id]: event.target.value }))} />
                  </label>
                ) : (
                  <p>{cue.english_text}<br /><strong>{cue.reason}</strong>. This cue needs timing review outside the editor.</p>
                )}
                <audio controls preload="none" aria-label={`Draft audio for ${cue.id}`} src={reviewAudio(job.id, cue.id, review.revision)} />
              </article>
            ))}
          </div>
          <button type="submit" disabled={!changed || saving}>
            {saving ? "Saving…" : "Save and resume"}
          </button>
        </form>
      )}
      <button type="button" className="secondary" disabled={saving} onClick={onReset}>Start a new dub</button>
    </section>
  );
}
