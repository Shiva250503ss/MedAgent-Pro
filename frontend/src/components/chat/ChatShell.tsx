"use client";

import { Activity, BookOpen, Send, Square, Trash2 } from "lucide-react";
import * as React from "react";

import { Message } from "@/components/chat/Message";
import { SourcesPanel } from "@/components/panels/SourcesPanel";
import { TracePanel } from "@/components/panels/TracePanel";
import { Button, Spinner } from "@/components/ui/primitives";
import { useChat } from "@/hooks/useChat";
import { cn } from "@/lib/utils";

const EXAMPLES = [
  "What is tuberculosis and how does it present?",
  "What causes persistent lower back pain?",
  "What are the risk factors for skin cancer?",
];

type Tab = "sources" | "trace";

export function ChatShell() {
  const { messages, liveTrace, busy, restoring, send, stop, clear } = useChat();
  const [input, setInput] = React.useState("");
  const [tab, setTab] = React.useState<Tab>("sources");
  const [focusedCite, setFocusedCite] = React.useState<number | null>(null);
  const [panelOpen, setPanelOpen] = React.useState(false);

  const endRef = React.useRef<HTMLDivElement>(null);
  const textRef = React.useRef<HTMLTextAreaElement>(null);

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant");
  const citations = lastAssistant?.citations ?? [];
  // While a turn is in flight the live trace is authoritative; afterwards the
  // completed message carries the full trace.
  const trace = busy ? liveTrace : (lastAssistant?.trace ?? liveTrace);

  React.useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  const submit = React.useCallback(() => {
    const text = input;
    if (!text.trim() || busy) return;
    setInput("");
    setFocusedCite(null);
    void send(text);
  }, [input, busy, send]);

  const onCite = React.useCallback((marker: number) => {
    setTab("sources");
    setPanelOpen(true);
    setFocusedCite(marker);
  }, []);

  return (
    <div className="flex min-h-0 flex-1">
      {/* ------------------------------------------------------- chat column */}
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="min-h-0 flex-1 overflow-y-auto">
          <div className="mx-auto max-w-3xl space-y-5 px-4 py-6">
            {restoring ? (
              <div className="flex justify-center py-10 text-muted-foreground">
                <Spinner />
              </div>
            ) : messages.length === 0 ? (
              <div className="py-10 text-center">
                <h1 className="text-lg font-semibold">Ask a medical question</h1>
                <p className="mx-auto mt-1.5 max-w-md text-sm text-muted-foreground">
                  Answers come only from an indexed corpus of medical reference
                  documents, are checked against those sources, and cite them.
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {EXAMPLES.map((e) => (
                    <button
                      key={e}
                      type="button"
                      onClick={() => {
                        setInput(e);
                        textRef.current?.focus();
                      }}
                      className="rounded-full border border-border px-3 py-1.5 text-xs text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                    >
                      {e}
                    </button>
                  ))}
                </div>
                <p className="mx-auto mt-8 max-w-md text-xs text-muted-foreground/70">
                  Not medical advice. Dosage and emergency questions are
                  deliberately declined and referred to a clinician.
                </p>
              </div>
            ) : (
              messages.map((m) => <Message key={m.id} msg={m} onCite={onCite} />)
            )}
            <div ref={endRef} />
          </div>
        </div>

        {/* ------------------------------------------------------- composer */}
        <div className="shrink-0 border-t border-border bg-background/80 backdrop-blur">
          <div className="mx-auto max-w-3xl px-4 py-3">
            <div className="flex items-end gap-2 rounded-lg border border-border bg-card p-2 focus-within:border-primary/50">
              <textarea
                ref={textRef}
                rows={1}
                value={input}
                disabled={busy}
                onChange={(e) => {
                  setInput(e.target.value);
                  e.target.style.height = "auto";
                  e.target.style.height = `${Math.min(e.target.scrollHeight, 160)}px`;
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    submit();
                  }
                }}
                placeholder="Ask about symptoms, conditions or treatments…"
                className="max-h-40 min-h-[2.25rem] flex-1 resize-none bg-transparent px-1.5 py-1.5 text-sm outline-none placeholder:text-muted-foreground disabled:opacity-60"
              />
              {busy ? (
                <Button variant="outline" size="icon" onClick={stop} aria-label="Stop">
                  <Square className="h-3.5 w-3.5" />
                </Button>
              ) : (
                <Button
                  size="icon"
                  onClick={submit}
                  disabled={!input.trim()}
                  aria-label="Send"
                >
                  <Send className="h-4 w-4" />
                </Button>
              )}
            </div>

            <div className="mt-1.5 flex items-center justify-between px-1">
              <span className="text-[11px] text-muted-foreground">
                Enter to send · Shift+Enter for a new line
              </span>
              {messages.length > 0 && !busy && (
                <button
                  type="button"
                  onClick={clear}
                  className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
                >
                  <Trash2 className="h-3 w-3" /> Clear
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* ------------------------------------------------------- side panel */}
      <aside
        className={cn(
          "flex w-[22rem] shrink-0 flex-col border-l border-border",
          "max-lg:fixed max-lg:inset-y-0 max-lg:right-0 max-lg:z-40 max-lg:w-[20rem] max-lg:bg-background max-lg:shadow-xl max-lg:transition-transform",
          !panelOpen && "max-lg:translate-x-full",
        )}
      >
        <div className="flex h-11 shrink-0 items-center gap-1 border-b border-border px-2">
          {(
            [
              ["sources", BookOpen, `Sources${citations.length ? ` (${citations.length})` : ""}`],
              ["trace", Activity, `Trace${trace.length ? ` (${trace.length})` : ""}`],
            ] as const
          ).map(([key, Icon, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setTab(key)}
              className={cn(
                "inline-flex flex-1 items-center justify-center gap-1.5 rounded-md px-2 py-1.5 text-xs font-medium transition-colors",
                tab === key
                  ? "bg-accent text-accent-foreground"
                  : "text-muted-foreground hover:text-foreground",
              )}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setPanelOpen(false)}
            className="rounded-md px-2 py-1.5 text-xs text-muted-foreground hover:text-foreground lg:hidden"
          >
            ✕
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto">
          {tab === "sources" ? (
            <SourcesPanel
              citations={citations}
              focused={focusedCite}
              onFocusHandled={() => setFocusedCite(null)}
            />
          ) : (
            <TracePanel events={trace} running={busy} />
          )}
        </div>
      </aside>

      {/* Mobile opener */}
      {!panelOpen && (
        <button
          type="button"
          onClick={() => setPanelOpen(true)}
          className="fixed bottom-24 right-4 z-30 inline-flex items-center gap-1.5 rounded-full border border-border bg-card px-3 py-2 text-xs shadow-lg lg:hidden"
        >
          <BookOpen className="h-3.5 w-3.5" />
          {citations.length || trace.length ? "Details" : "Panel"}
        </button>
      )}
    </div>
  );
}
