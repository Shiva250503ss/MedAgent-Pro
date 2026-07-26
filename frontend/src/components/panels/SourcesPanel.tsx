"use client";

import { BookOpen, ExternalLink, FileText } from "lucide-react";
import * as React from "react";

import { Badge } from "@/components/ui/primitives";
import type { Citation } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * Citations sidebar. Every marker in an answer resolves to the exact retrieved
 * passage here -- for a medical assistant, being able to check the source is
 * the difference between an answer and a claim.
 */
export function SourcesPanel({
  citations,
  focused,
  onFocusHandled,
}: {
  citations: Citation[];
  focused: number | null;
  onFocusHandled: () => void;
}) {
  const [manuallyOpen, setManuallyOpen] = React.useState<number | null>(null);
  const refs = React.useRef<Map<number, HTMLDivElement>>(new Map());

  // The focused marker counts as open without being copied into state, so the
  // effect only has to do the genuinely external work: scrolling.
  React.useEffect(() => {
    if (focused == null) return;
    refs.current.get(focused)?.scrollIntoView({ behavior: "smooth", block: "center" });
    const t = setTimeout(onFocusHandled, 1200);
    return () => clearTimeout(t);
  }, [focused, onFocusHandled]);

  if (!citations.length) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
        <BookOpen className="h-7 w-7 text-muted-foreground/40" />
        <p className="text-sm text-muted-foreground">No sources yet</p>
        <p className="text-xs text-muted-foreground/70">
          Ask a medical question and the passages behind the answer appear here.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-2 p-3">
      {citations.map((c) => {
        const isOpen = manuallyOpen === c.marker || focused === c.marker;
        const isWeb = c.filename.startsWith("http");
        return (
          <div
            key={c.chunk_id}
            ref={(el) => {
              if (el) refs.current.set(c.marker, el);
            }}
            className={cn(
              "rounded-lg border transition-colors",
              focused === c.marker
                ? "border-primary bg-primary/5"
                : "border-border bg-card hover:border-primary/40",
            )}
          >
            <button
              type="button"
              onClick={() => setManuallyOpen(isOpen ? null : c.marker)}
              aria-expanded={isOpen}
              className="flex w-full items-start gap-2.5 px-3 py-2.5 text-left"
            >
              <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded border border-primary/30 bg-primary/10 text-[11px] font-semibold text-primary">
                {c.marker}
              </span>
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5 text-xs font-medium">
                  {isWeb ? (
                    <ExternalLink className="h-3 w-3 shrink-0 text-muted-foreground" />
                  ) : (
                    <FileText className="h-3 w-3 shrink-0 text-muted-foreground" />
                  )}
                  <span className="truncate">{c.citation}</span>
                </span>
                {c.section && (
                  <span className="mt-0.5 block truncate text-[11px] text-muted-foreground">
                    {c.section}
                  </span>
                )}
              </span>
              {c.score > 0 && (
                <Badge tone={c.score > 0.7 ? "success" : "neutral"} className="shrink-0">
                  {c.score.toFixed(2)}
                </Badge>
              )}
            </button>

            {isOpen && (
              <div className="border-t border-border px-3 py-2.5">
                <p className="max-h-64 overflow-y-auto whitespace-pre-wrap text-xs leading-relaxed text-muted-foreground">
                  {c.text}
                </p>
                {isWeb && (
                  <a
                    href={c.filename}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="mt-2 inline-flex items-center gap-1 text-xs text-primary hover:underline"
                  >
                    Open source <ExternalLink className="h-3 w-3" />
                  </a>
                )}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
