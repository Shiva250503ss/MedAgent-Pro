"use client";

import { AlertTriangle, Globe, ShieldAlert, User } from "lucide-react";
import * as React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { Badge, TypingDots } from "@/components/ui/primitives";
import type { ChatMessage } from "@/lib/types";
import { cn } from "@/lib/utils";

const CITATION = /\[(\d{1,2})\]/g;

/**
 * Replace `[n]` markers in a text node with clickable buttons.
 *
 * Runs on the rendered text rather than the raw markdown so it cannot corrupt
 * link syntax or fenced code, and only fires for markers that map to a real
 * source -- a stray `[7]` with six citations stays plain text rather than
 * becoming a dead control.
 */
function linkCitations(
  node: React.ReactNode,
  max: number,
  onCite: (n: number) => void,
): React.ReactNode {
  if (typeof node === "string") {
    if (max === 0) return node;
    const out: React.ReactNode[] = [];
    let last = 0;
    let match: RegExpExecArray | null;
    CITATION.lastIndex = 0;

    while ((match = CITATION.exec(node)) !== null) {
      const n = Number(match[1]);
      if (n < 1 || n > max) continue;
      if (match.index > last) out.push(node.slice(last, match.index));
      out.push(
        <button
          key={`${match.index}-${n}`}
          type="button"
          onClick={() => onCite(n)}
          title={`Jump to source ${n}`}
          className="mx-0.5 inline-flex h-[1.15em] min-w-[1.15em] translate-y-[-1px] items-center justify-center rounded border border-primary/30 bg-primary/10 px-1 align-middle text-[0.72em] font-semibold text-primary transition-colors hover:bg-primary/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {n}
        </button>,
      );
      last = match.index + match[0].length;
    }
    if (!out.length) return node;
    if (last < node.length) out.push(node.slice(last));
    return out;
  }

  if (Array.isArray(node)) {
    return node.map((child, i) => (
      <React.Fragment key={i}>{linkCitations(child, max, onCite)}</React.Fragment>
    ));
  }
  return node;
}

function RouteBadge({ route }: { route: ChatMessage["route"] }) {
  if (route === "high_risk") {
    return (
      <Badge tone="danger">
        <ShieldAlert className="h-3 w-3" /> safety deferral
      </Badge>
    );
  }
  if (route === "out_of_scope") {
    return (
      <Badge tone="warning">
        <Globe className="h-3 w-3" /> web search
      </Badge>
    );
  }
  return null;
}

function FaithBadge({ msg }: { msg: ChatMessage }) {
  if (!msg.faithfulness || msg.faithfulness === "skipped") return null;
  if (msg.faithfulness === "supported") {
    return <Badge tone="success">verified against sources</Badge>;
  }
  return (
    <Badge tone="warning">
      <AlertTriangle className="h-3 w-3" />
      {msg.faithfulness === "partial" ? "partially supported" : "unsupported"}
    </Badge>
  );
}

export function Message({
  msg,
  onCite,
}: {
  msg: ChatMessage;
  onCite: (marker: number) => void;
}) {
  const maxMarker = msg.citations?.length ?? 0;

  if (msg.role === "user") {
    return (
      <div className="animate-fade-up flex justify-end gap-3">
        <div className="max-w-[85%] rounded-lg rounded-br-sm bg-primary px-3.5 py-2.5 text-sm text-primary-foreground">
          {msg.content}
        </div>
        <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-muted text-muted-foreground">
          <User className="h-3.5 w-3.5" />
        </div>
      </div>
    );
  }

  return (
    <div className="animate-fade-up flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/12 text-xs font-semibold text-primary">
        MA
      </div>

      <div className="min-w-0 flex-1 space-y-2">
        {msg.error ? (
          <div className="rounded-lg border border-danger/30 bg-danger/8 px-3.5 py-2.5 text-sm">
            <p className="font-medium text-danger">Something went wrong</p>
            <p className="mt-1 text-muted-foreground">{msg.error}</p>
          </div>
        ) : (
          <div
            className={cn(
              "prose-chat rounded-lg rounded-tl-sm border border-border bg-card px-3.5 py-2.5 text-sm",
              msg.route === "high_risk" && "border-danger/30 bg-danger/5",
            )}
          >
            {msg.content ? (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  p: ({ children }) => <p>{linkCitations(children, maxMarker, onCite)}</p>,
                  li: ({ children }) => <li>{linkCitations(children, maxMarker, onCite)}</li>,
                  a: ({ href, children }) => (
                    <a href={href} target="_blank" rel="noopener noreferrer">
                      {children}
                    </a>
                  ),
                }}
              >
                {msg.content}
              </ReactMarkdown>
            ) : (
              <span className="text-muted-foreground">
                <TypingDots />
              </span>
            )}
          </div>
        )}

        {!msg.streaming && !msg.error && (
          <div className="flex flex-wrap items-center gap-1.5">
            <RouteBadge route={msg.route} />
            <FaithBadge msg={msg} />
            {maxMarker > 0 && (
              <Badge tone="neutral">
                {maxMarker} source{maxMarker === 1 ? "" : "s"}
              </Badge>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
