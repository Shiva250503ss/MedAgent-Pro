/** Typed client for the MedAgent Pro API. */

import type {
  CorpusFile,
  FinalPayload,
  IngestJob,
  McpTool,
  Readiness,
  SystemInfo,
  TraceEvent,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") ?? "http://127.0.0.1:8000";

const V1 = `${API_BASE}/api/v1`;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${V1}${path}`, {
      // The session cookie is httpOnly, so it must ride along explicitly.
      credentials: "include",
      ...init,
    });
  } catch {
    throw new ApiError(`cannot reach the API at ${API_BASE}. Is the backend running?`);
  }

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* response had no JSON body */
    }
    throw new ApiError(detail, res.status);
  }
  return (await res.json()) as T;
}

export const api = {
  systemInfo: () => getJson<SystemInfo>("/system/info"),
  readiness: () => getJson<Readiness>("/ready"),
  tools: () => getJson<{ connected: boolean; tools: McpTool[] }>("/agent/tools"),
  graph: () => getJson<{ mermaid: string }>("/agent/graph"),
  history: () =>
    getJson<{ session_id: string; has_history: boolean; state: FinalPayload | null }>(
      "/chat/history",
    ),

  corpus: () => getJson<{ files: CorpusFile[]; count: number }>("/admin/corpus"),
  jobs: () => getJson<{ jobs: IngestJob[] }>("/admin/jobs"),
  job: (id: string) => getJson<IngestJob>(`/admin/jobs/${id}`),
  reindex: (recreate: boolean, force: boolean) =>
    getJson<IngestJob>("/admin/reindex", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ recreate, force }),
    }),

  async upload(file: File): Promise<{ filename: string; job_id: string }> {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${V1}/admin/documents`, {
      method: "POST",
      credentials: "include",
      body: form,
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        detail = String((await res.json())?.detail ?? detail);
      } catch {
        /* no body */
      }
      throw new ApiError(detail, res.status);
    }
    return res.json();
  },
};

/** Callbacks for a streaming chat turn. */
export interface StreamHandlers {
  onStart?: (sessionId: string) => void;
  onTrace?: (event: TraceEvent) => void;
  onToken?: (text: string) => void;
  onFinal?: (payload: FinalPayload) => void;
  onError?: (message: string) => void;
}

/**
 * Stream a chat turn over SSE.
 *
 * Uses `fetch` + a manual parser rather than `EventSource`, which cannot issue
 * POST requests or send a body. Returns an abort function.
 */
export function streamChat(
  message: string,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  return (async () => {
    let res: Response;
    try {
      res = await fetch(`${V1}/chat/stream`, {
        method: "POST",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
        signal,
      });
    } catch (err) {
      if ((err as Error)?.name === "AbortError") return;
      handlers.onError?.(
        `cannot reach the API at ${API_BASE}. Is the backend running?`,
      );
      return;
    }

    if (!res.ok || !res.body) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        detail = String((await res.json())?.detail ?? detail);
      } catch {
        /* no body */
      }
      handlers.onError?.(detail);
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        // SSE frames are separated by a blank line. Keep the trailing partial
        // frame in the buffer until its terminator arrives.
        const frames = buffer.split(/\r?\n\r?\n/);
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let event = "message";
          const dataLines: string[] = [];

          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;

          let payload: unknown;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          switch (event) {
            case "start":
              handlers.onStart?.((payload as { session_id: string }).session_id);
              break;
            case "trace":
              handlers.onTrace?.(payload as TraceEvent);
              break;
            case "token":
              handlers.onToken?.((payload as { text: string }).text);
              break;
            case "final":
              handlers.onFinal?.(payload as FinalPayload);
              break;
            case "error":
              handlers.onError?.((payload as { message: string }).message);
              break;
          }
        }
      }
    } catch (err) {
      if ((err as Error)?.name !== "AbortError") {
        handlers.onError?.((err as Error).message);
      }
    } finally {
      reader.releaseLock();
    }
  })();
}
