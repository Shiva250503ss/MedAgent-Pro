"use client";

import {
  Activity,
  ChevronRight,
  CircleDot,
  FileSearch,
  Filter,
  ListFilter,
  PenLine,
  Quote,
  Route as RouteIcon,
  ShieldAlert,
  Sparkles,
  Globe,
  Scissors,
  BadgeCheck,
} from "lucide-react";
import * as React from "react";

import type { TraceEvent } from "@/lib/types";
import { cn, formatMs, nodeLabel } from "@/lib/utils";

const ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  router: RouteIcon,
  safety_guardrail: ShieldAlert,
  web_fallback: Globe,
  query_planner: ListFilter,
  retrieve: FileSearch,
  rerank: Filter,
  grade: CircleDot,
  rewrite_query: PenLine,
  compress_context: Scissors,
  generate: Sparkles,
  verify_faithfulness: BadgeCheck,
  add_citations: Quote,
  no_answer: ShieldAlert,
};

/** Nodes whose outcome is worth colouring rather than leaving neutral. */
function toneFor(ev: TraceEvent): string {
  if (ev.node === "safety_guardrail" || ev.node === "no_answer") return "text-danger";
  if (ev.node === "web_fallback") return "text-warning";
  if (ev.node === "verify_faithfulness") {
    return ev.data?.verdict === "supported" ? "text-success" : "text-warning";
  }
  if (ev.node === "router") {
    const r = ev.data?.route;
    if (r === "high_risk") return "text-danger";
    if (r === "out_of_scope") return "text-warning";
  }
  return "text-primary";
}

/**
 * Live view of the path a response took through the agent graph.
 *
 * This is the product's answer to "why should I believe this" -- routing
 * decision, retrieval strategy, how many passages survived grading, and whether
 * the answer passed verification, all visible rather than implied.
 */
export function TracePanel({
  events,
  running,
}: {
  events: TraceEvent[];
  running: boolean;
}) {
  const [expanded, setExpanded] = React.useState<number | null>(null);
  const total = events.reduce((sum, e) => sum + e.duration_ms, 0);

  if (!events.length) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 px-6 text-center">
        <Activity className="h-7 w-7 text-muted-foreground/40" />
        <p className="text-sm text-muted-foreground">No trace yet</p>
        <p className="text-xs text-muted-foreground/70">
          Each step the agent takes will appear here as it happens.
        </p>
      </div>
    );
  }

  return (
    <div className="p-3">
      <div className="mb-2 flex items-center justify-between px-1 text-xs text-muted-foreground">
        <span>
          {events.length} step{events.length === 1 ? "" : "s"}
        </span>
        <span className="tabular-nums">{formatMs(total)}</span>
      </div>

      <ol className="relative space-y-1 pl-4">
        {/* Connector rail */}
        <span
          aria-hidden
          className="absolute left-[7px] top-2 bottom-2 w-px bg-border"
        />

        {events.map((ev, i) => {
          const Icon = ICONS[ev.node] ?? CircleDot;
          const tone = toneFor(ev);
          const isOpen = expanded === i;
          const hasData = ev.data && Object.keys(ev.data).length > 0;

          return (
            <li key={`${ev.node}-${i}`} className="animate-fade-up relative">
              <span
                aria-hidden
                className={cn(
                  "absolute -left-4 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full border-2 border-background bg-background",
                  tone,
                )}
              >
                <Icon className="h-3 w-3" />
              </span>

              <button
                type="button"
                onClick={() => hasData && setExpanded(isOpen ? null : i)}
                className={cn(
                  "w-full rounded-md px-2 py-1.5 text-left transition-colors",
                  hasData && "hover:bg-accent",
                )}
              >
                <span className="flex items-baseline justify-between gap-2">
                  <span className="flex items-center gap-1 text-xs font-medium capitalize">
                    {hasData && (
                      <ChevronRight
                        className={cn(
                          "h-3 w-3 shrink-0 transition-transform",
                          isOpen && "rotate-90",
                        )}
                      />
                    )}
                    {nodeLabel(ev.node)}
                  </span>
                  <span className="shrink-0 text-[11px] tabular-nums text-muted-foreground">
                    {formatMs(ev.duration_ms)}
                  </span>
                </span>
                <span className="mt-0.5 block text-[11px] leading-snug text-muted-foreground">
                  {ev.detail}
                </span>
              </button>

              {isOpen && hasData && (
                <pre className="mx-2 mb-1 mt-1 overflow-x-auto rounded-md bg-muted p-2 text-[10px] leading-relaxed text-muted-foreground">
                  {JSON.stringify(ev.data, null, 2)}
                </pre>
              )}
            </li>
          );
        })}

        {running && (
          <li className="relative">
            <span
              aria-hidden
              className="absolute -left-4 top-2 flex h-3.5 w-3.5 items-center justify-center rounded-full border-2 border-background bg-background text-muted-foreground"
            >
              <CircleDot className="h-3 w-3 animate-pulse" />
            </span>
            <span className="block px-2 py-1.5 text-xs text-muted-foreground">
              working…
            </span>
          </li>
        )}
      </ol>
    </div>
  );
}
