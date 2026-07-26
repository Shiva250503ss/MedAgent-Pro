"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api, streamChat } from "@/lib/api";
import type { ChatMessage, TraceEvent } from "@/lib/types";

let counter = 0;
const nextId = () => `m${++counter}-${Date.now()}`;

/**
 * Drives a streaming chat turn.
 *
 * Trace events for the in-flight turn are kept separately from the message so
 * the trace panel can render the agent's progress *before* any answer tokens
 * exist -- routing, retrieval and grading all happen first, and on the
 * high-risk path no tokens are ever produced.
 */
export function useChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [liveTrace, setLiveTrace] = useState<TraceEvent[]>([]);
  const [busy, setBusy] = useState(false);
  const [restoring, setRestoring] = useState(true);
  const abortRef = useRef<AbortController | null>(null);

  // Restore the last turn of this session so a refresh is not a blank slate.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await api.history();
        if (cancelled || !res.has_history || !res.state?.answer) return;
        setMessages([
          {
            id: nextId(),
            role: "assistant",
            content: res.state.answer,
            citations: res.state.citations,
            trace: res.state.trace,
            route: res.state.route,
            faithfulness: res.state.faithfulness,
            lowConfidence: res.state.low_confidence,
          },
        ]);
      } catch {
        // A missing or unreachable history endpoint must not block the UI.
      } finally {
        if (!cancelled) setRestoring(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || busy) return;

      const userMsg: ChatMessage = { id: nextId(), role: "user", content: trimmed };
      const assistantId = nextId();
      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        streaming: true,
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setLiveTrace([]);
      setBusy(true);

      const controller = new AbortController();
      abortRef.current = controller;

      const patch = (fn: (m: ChatMessage) => ChatMessage) =>
        setMessages((prev) => prev.map((m) => (m.id === assistantId ? fn(m) : m)));

      await streamChat(
        trimmed,
        {
          onTrace: (event) => setLiveTrace((prev) => [...prev, event]),
          onToken: (t) => patch((m) => ({ ...m, content: m.content + t })),
          onFinal: (payload) =>
            patch((m) => ({
              ...m,
              // Prefer the final answer: the safety and web-fallback branches
              // never stream tokens, so `content` can still be empty here.
              content: payload.answer || m.content,
              citations: payload.citations,
              trace: payload.trace,
              route: payload.route,
              faithfulness: payload.faithfulness,
              lowConfidence: payload.low_confidence,
              streaming: false,
            })),
          onError: (message) =>
            patch((m) => ({ ...m, error: message, streaming: false })),
        },
        controller.signal,
      );

      patch((m) => ({ ...m, streaming: false }));
      setBusy(false);
      abortRef.current = null;
    },
    [busy],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setBusy(false);
  }, []);

  const clear = useCallback(() => {
    if (busy) return;
    setMessages([]);
    setLiveTrace([]);
  }, [busy]);

  return { messages, liveTrace, busy, restoring, send, stop, clear };
}
