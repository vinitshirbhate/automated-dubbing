export type DubJob = {
  id: string;
  status: "queued" | "running" | "complete" | "failed";
  stage?: string | null;
  detail?: string | null;
  completed?: number | null;
  total?: number | null;
  error?: string | null;
  output_url?: string | null;
};

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

async function request(path: string, options?: RequestInit): Promise<DubJob> {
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
  return request("/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, resume }),
  });
}

export function getDub(id: string, signal: AbortSignal) {
  return request(`/jobs/${encodeURIComponent(id)}`, { signal });
}

export function downloadDub(id: string) {
  return `/api/jobs/${encodeURIComponent(id)}/output`;
}
