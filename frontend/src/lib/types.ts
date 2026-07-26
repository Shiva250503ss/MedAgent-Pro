/** Wire types mirroring the FastAPI schemas in backend/app. */

export type Route = "in_scope" | "out_of_scope" | "high_risk";

export type Faithfulness = "supported" | "partial" | "unsupported" | "skipped";

export interface Citation {
  marker: number;
  chunk_id: string;
  filename: string;
  citation: string;
  section: string | null;
  page_start: number | null;
  page_end: number | null;
  text: string;
  score: number;
}

export interface TraceEvent {
  node: string;
  detail: string;
  data: Record<string, unknown>;
  duration_ms: number;
  at: string;
}

export interface FinalPayload {
  answer: string;
  session_id: string;
  route: Route | null;
  faithfulness: Faithfulness | null;
  low_confidence: boolean;
  citations: Citation[];
  trace: TraceEvent[];
}

export interface SystemInfo {
  model_name: string;
  utility_model_name: string;
  embedding_model: string;
  reranker_model: string;
  collection: string;
  indexed_chunks: number;
  retrieval_top_k: number;
  rerank_top_n: number;
}

export interface Readiness {
  ready: boolean;
  qdrant: boolean;
  ollama: boolean;
  collection_exists: boolean;
  indexed_chunks: number;
}

export interface McpTool {
  name: string;
  server: string;
  description: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  /** Present once the turn completes. */
  citations?: Citation[];
  trace?: TraceEvent[];
  route?: Route | null;
  faithfulness?: Faithfulness | null;
  lowConfidence?: boolean;
  error?: string;
  /** True while tokens are still arriving. */
  streaming?: boolean;
}

export interface IngestJob {
  job_id: string;
  state: "queued" | "running" | "done" | "failed";
  detail: string;
  documents_processed: number;
  documents_skipped: number;
  chunks_indexed: number;
  failures: string[];
  started_at: string;
  finished_at: string | null;
}

export interface CorpusFile {
  filename: string;
  size_bytes: number;
}
