import type { Provider } from "./storage";

export interface Sentiment {
  compound: number;
  positive: number;
  negative: number;
  neutral: number;
}

export interface PgdDimension {
  score: number;
  raw_score: number;
  primary_markers_found: string[];
  secondary_markers_found: string[];
  description: string;
}

export interface Pgd {
  dimensions: Record<string, PgdDimension>;
  composite_score: number;
  risk_level: string;
  elevated_dimensions: string[];
}

export interface Stage1 {
  text_length: number;
  sentiment: Sentiment;
  emotions: Record<string, number | string>;
  linguistic: Record<string, number | string>;
  pgd: Pgd;
}

export interface ScreenResponse {
  stage1: Stage1;
  stage2_interpretation: string | null;
  stage2_error?: string;
  provider: Provider;
  model: string;
  error?: string;
}

export interface ScreenRequest {
  text: string;
  provider: Provider;
  api_key?: string;
  model?: string;
}

export async function screen(req: ScreenRequest): Promise<ScreenResponse> {
  const res = await fetch("/api/screen", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error ?? `Request failed (${res.status})`);
  return data;
}
