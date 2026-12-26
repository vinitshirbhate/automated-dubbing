export type DubJob = {
  id: string;
  status: "queued" | "running" | "complete" | "failed" | "needs_review";
  stage?: string | null;
  detail?: string | null;
  completed?: number | null;
  total?: number | null;
  error?: string | null;
  output_url?: string | null;
};

export type CueReview = {
  revision: string;
  cues: {
    id: string;
    start_ms: number;
    window_ms: number;
    audio_ms: number;
    english_text: string;
    reason: string;
    editable: boolean;
  }[];
};

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const timeout = AbortSignal.timeout(15000);
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      ...options,
      signal: options?.signal
        ? AbortSignal.any([options.signal, timeout])
        : timeout,
    });
  } catch (error) {
    if (options?.signal?.aborted) throw error;
    throw new ApiError("Couldn't reach the dubbing server. Make sure FastAPI is running.", 0);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string"
      ? body.detail
      : body?.detail?.[0]?.msg;
    throw new ApiError(
      detail ?? (response.status >= 500
        ? "The dubbing server is unavailable. Make sure FastAPI is running."
        : "The request could not be completed."),
      response.status,
    );
  }
  return response.json();
}

export function submitDub(url: string, resume: boolean) {
  return request<DubJob>("/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, resume }),
  });
}

export function getDub(id: string, signal: AbortSignal) {
  return request<DubJob>(`/jobs/${encodeURIComponent(id)}`, { signal });
}

export function getReview(id: string, signal: AbortSignal) {
  return request<CueReview>(`/jobs/${encodeURIComponent(id)}/review`, { signal });
}

export function reviewAudio(id: string, cueId: string, revision: string) {
  return `/api/jobs/${encodeURIComponent(id)}/review/${encodeURIComponent(cueId)}/audio?revision=${encodeURIComponent(revision)}`;
}

export function resumeDub(id: string, revision: string, edits: Record<string, string>) {
  return request<DubJob>(`/jobs/${encodeURIComponent(id)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ revision, edits }),
  });
}

export function downloadDub(id: string) {
  return `/api/jobs/${encodeURIComponent(id)}/output`;
}
