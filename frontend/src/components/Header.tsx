"use client";

import { Activity, Cpu, Moon, Settings, Sun, Wrench } from "lucide-react";
import { useTheme } from "next-themes";
import Link from "next/link";
import * as React from "react";

import { Badge, Button, Hint, Spinner } from "@/components/ui/primitives";
import { api } from "@/lib/api";
import type { McpTool, Readiness, SystemInfo } from "@/lib/types";

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();

  // Both icons are rendered and CSS picks one from the `dark` class that
  // next-themes puts on <html>. Doing it in CSS rather than with a `mounted`
  // state flag avoids both a hydration mismatch and a setState-in-effect.
  return (
    <Button
      variant="ghost"
      size="icon"
      aria-label="Toggle theme"
      onClick={() => setTheme(resolvedTheme === "dark" ? "light" : "dark")}
    >
      <Moon className="h-4 w-4 dark:hidden" />
      <Sun className="hidden h-4 w-4 dark:block" />
    </Button>
  );
}

export function Header() {
  const [info, setInfo] = React.useState<SystemInfo | null>(null);
  const [ready, setReady] = React.useState<Readiness | null>(null);
  const [tools, setTools] = React.useState<McpTool[]>([]);
  const [failed, setFailed] = React.useState(false);

  React.useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [i, r, t] = await Promise.all([
          api.systemInfo(),
          api.readiness(),
          api.tools().catch(() => ({ connected: false, tools: [] })),
        ]);
        if (cancelled) return;
        setInfo(i);
        setReady(r);
        setTools(t.tools);
      } catch {
        if (!cancelled) setFailed(true);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-border px-4">
      <div className="flex min-w-0 items-center gap-3">
        <Link href="/" className="flex items-center gap-2">
          <span className="flex h-7 w-7 items-center justify-center rounded-md bg-primary text-xs font-bold text-primary-foreground">
            M
          </span>
          <span className="text-sm font-semibold">MedAgent Pro</span>
        </Link>

        {/* The active model is always visible -- swapping in a fine-tuned
            model changes answers, so which one produced them must not be a
            mystery. */}
        {info ? (
          <Hint label="Active generation model">
            <Badge tone="primary" className="hidden font-mono text-[11px] sm:inline-flex">
              <Cpu className="h-3 w-3" />
              {info.model_name}
            </Badge>
          </Hint>
        ) : failed ? (
          <Badge tone="danger">backend unreachable</Badge>
        ) : (
          <Spinner className="text-muted-foreground" />
        )}
      </div>

      <div className="flex items-center gap-1.5">
        {ready && (
          <Hint
            label={`Qdrant ${ready.qdrant ? "up" : "down"} · Ollama ${
              ready.ollama ? "up" : "down"
            } · ${ready.indexed_chunks.toLocaleString()} chunks`}
          >
            <Badge tone={ready.ready ? "success" : "warning"} className="hidden md:inline-flex">
              <Activity className="h-3 w-3" />
              {ready.indexed_chunks.toLocaleString()} chunks
            </Badge>
          </Hint>
        )}

        {tools.length > 0 && (
          <Hint label={tools.map((t) => `${t.name} (${t.server})`).join(" · ")}>
            <Badge tone="neutral" className="hidden lg:inline-flex">
              <Wrench className="h-3 w-3" />
              {tools.length} MCP tools
            </Badge>
          </Hint>
        )}

        <Link href="/admin">
          <Button variant="ghost" size="icon" aria-label="Admin">
            <Settings className="h-4 w-4" />
          </Button>
        </Link>
        <ThemeToggle />
      </div>
    </header>
  );
}
