"use client";

import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileText,
  RefreshCw,
  Upload,
} from "lucide-react";
import * as React from "react";

import { Header } from "@/components/Header";
import { Badge, Button, Card, Spinner } from "@/components/ui/primitives";
import { api, ApiError } from "@/lib/api";
import type { CorpusFile, IngestJob } from "@/lib/types";
import { cn, formatBytes } from "@/lib/utils";

/** Poll a job until it leaves a running state. */
function useJobPolling(jobId: string | null) {
  const [job, setJob] = React.useState<IngestJob | null>(null);

  React.useEffect(() => {
    if (!jobId) return;
    let stop = false;

    const tick = async () => {
      try {
        const j = await api.job(jobId);
        if (stop) return;
        setJob(j);
        if (j.state === "queued" || j.state === "running") {
          setTimeout(tick, 1500);
        }
      } catch {
        /* keep the last known state */
      }
    };
    void tick();

    return () => {
      stop = true;
    };
  }, [jobId]);

  return job;
}

export default function AdminPage() {
  const [files, setFiles] = React.useState<CorpusFile[]>([]);
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState<string | null>(null);
  const [uploading, setUploading] = React.useState(false);
  const [jobId, setJobId] = React.useState<string | null>(null);
  const [dragging, setDragging] = React.useState(false);
  const inputRef = React.useRef<HTMLInputElement>(null);

  const job = useJobPolling(jobId);
  const jobRunning = job?.state === "queued" || job?.state === "running";

  const refresh = React.useCallback(async () => {
    try {
      const res = await api.corpus();
      setFiles(res.files);
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  // Initial load, and a reload once ingestion finishes. Written as an inline
  // async IIFE with a cancelled flag rather than calling `refresh()` directly:
  // the state updates then happen in a callback rather than synchronously in
  // the effect body, and a late response cannot update an unmounted component.
  const finishedJobId = job && !jobRunning ? job.job_id : null;
  React.useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await api.corpus();
        if (cancelled) return;
        setFiles(res.files);
        setError(null);
      } catch (e) {
        if (!cancelled) setError(e instanceof ApiError ? e.message : String(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [finishedJobId]);

  const upload = React.useCallback(
    async (file: File) => {
      setUploading(true);
      setError(null);
      try {
        const res = await api.upload(file);
        setJobId(res.job_id);
        await refresh();
      } catch (e) {
        setError(e instanceof ApiError ? e.message : String(e));
      } finally {
        setUploading(false);
      }
    },
    [refresh],
  );

  const reindex = React.useCallback(async (recreate: boolean) => {
    setError(null);
    try {
      const j = await api.reindex(recreate, recreate);
      setJobId(j.job_id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  }, []);

  return (
    <div className="flex h-dvh flex-col">
      <Header />

      <main className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-5 px-4 py-8">
          <div>
            <h1 className="text-lg font-semibold">Corpus administration</h1>
            <p className="mt-1 text-sm text-muted-foreground">
              Add documents to the medical knowledge base and rebuild the index.
            </p>
          </div>

          {error && (
            <Card className="border-danger/30 bg-danger/5 p-3 text-sm">
              <span className="flex items-center gap-2 text-danger">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                {error}
              </span>
            </Card>
          )}

          {/* ------------------------------------------------------ upload */}
          <Card className="p-4">
            <h2 className="flex items-center gap-2 text-sm font-medium">
              <Upload className="h-4 w-4" /> Upload a PDF
            </h2>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void upload(f);
              }}
              onClick={() => inputRef.current?.click()}
              className={cn(
                "mt-3 flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-lg border-2 border-dashed px-4 py-8 text-center transition-colors",
                dragging ? "border-primary bg-primary/5" : "border-border hover:border-primary/40",
              )}
            >
              {uploading ? (
                <Spinner className="text-primary" />
              ) : (
                <>
                  <FileText className="h-6 w-6 text-muted-foreground/50" />
                  <p className="text-sm">Drop a PDF here, or click to choose</p>
                  <p className="text-xs text-muted-foreground">
                    Ingestion starts automatically. Max 50MB.
                  </p>
                </>
              )}
              <input
                ref={inputRef}
                type="file"
                accept="application/pdf,.pdf"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void upload(f);
                  e.target.value = "";
                }}
              />
            </div>
          </Card>

          {/* ------------------------------------------------------- job */}
          {job && (
            <Card className="p-4">
              <div className="flex items-center justify-between">
                <h2 className="flex items-center gap-2 text-sm font-medium">
                  {jobRunning ? (
                    <Spinner className="text-primary" />
                  ) : job.state === "done" ? (
                    <CheckCircle2 className="h-4 w-4 text-success" />
                  ) : (
                    <AlertTriangle className="h-4 w-4 text-danger" />
                  )}
                  Ingestion job
                </h2>
                <Badge
                  tone={
                    job.state === "done"
                      ? "success"
                      : job.state === "failed"
                        ? "danger"
                        : "primary"
                  }
                >
                  {job.state}
                </Badge>
              </div>

              <p className="mt-2 text-sm text-muted-foreground">{job.detail}</p>

              {job.state === "done" && (
                <div className="mt-3 grid grid-cols-3 gap-3 text-center">
                  {[
                    ["processed", job.documents_processed],
                    ["skipped", job.documents_skipped],
                    ["chunks", job.chunks_indexed],
                  ].map(([label, value]) => (
                    <div key={label as string} className="rounded-md bg-muted p-2">
                      <p className="text-base font-semibold tabular-nums">{value}</p>
                      <p className="text-[11px] text-muted-foreground">{label}</p>
                    </div>
                  ))}
                </div>
              )}

              {job.failures.length > 0 && (
                <ul className="mt-3 space-y-1 text-xs text-danger">
                  {job.failures.map((f) => (
                    <li key={f}>• {f}</li>
                  ))}
                </ul>
              )}
            </Card>
          )}

          {/* ---------------------------------------------------- corpus */}
          <Card className="p-4">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-sm font-medium">
                <Database className="h-4 w-4" /> Corpus
                {!loading && (
                  <Badge tone="neutral">
                    {files.length} file{files.length === 1 ? "" : "s"}
                  </Badge>
                )}
              </h2>
              <div className="flex gap-2">
                <Button
                  variant="outline"
                  size="sm"
                  disabled={jobRunning}
                  onClick={() => void reindex(false)}
                >
                  <RefreshCw className={cn("h-3.5 w-3.5", jobRunning && "animate-spin")} />
                  Re-ingest
                </Button>
                <Button
                  variant="danger"
                  size="sm"
                  disabled={jobRunning}
                  onClick={() => {
                    if (
                      confirm(
                        "Rebuild deletes the entire vector collection and re-indexes every document. Continue?",
                      )
                    ) {
                      void reindex(true);
                    }
                  }}
                >
                  Rebuild
                </Button>
              </div>
            </div>

            {loading ? (
              <div className="flex justify-center py-6 text-muted-foreground">
                <Spinner />
              </div>
            ) : files.length === 0 ? (
              <p className="py-6 text-center text-sm text-muted-foreground">
                No documents in the corpus yet.
              </p>
            ) : (
              <ul className="mt-3 divide-y divide-border">
                {files.map((f) => (
                  <li
                    key={f.filename}
                    className="flex items-center justify-between gap-3 py-2 text-sm"
                  >
                    <span className="flex min-w-0 items-center gap-2">
                      <FileText className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
                      <span className="truncate">{f.filename}</span>
                    </span>
                    <span className="shrink-0 text-xs tabular-nums text-muted-foreground">
                      {formatBytes(f.size_bytes)}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Card>
        </div>
      </main>
    </div>
  );
}
