export type Provider = "anthropic" | "openai";

const KEY_PREFIX = "grief-screener.apikey.";
const PROVIDER_KEY = "grief-screener.provider";
const MODEL_PREFIX = "grief-screener.model.";

export const DEFAULT_MODELS: Record<Provider, string> = {
  anthropic: "claude-sonnet-4-5-20250929",
  openai: "gpt-4o-mini",
};

export function getProvider(): Provider {
  const v = localStorage.getItem(PROVIDER_KEY);
  return v === "openai" ? "openai" : "anthropic";
}

export function setProvider(p: Provider) {
  localStorage.setItem(PROVIDER_KEY, p);
}

export function getApiKey(p: Provider): string {
  return localStorage.getItem(KEY_PREFIX + p) ?? "";
}

export function setApiKey(p: Provider, key: string) {
  if (key) localStorage.setItem(KEY_PREFIX + p, key);
  else localStorage.removeItem(KEY_PREFIX + p);
}

export function getModel(p: Provider): string {
  return localStorage.getItem(MODEL_PREFIX + p) || DEFAULT_MODELS[p];
}

export function setModel(p: Provider, model: string) {
  if (model && model !== DEFAULT_MODELS[p]) {
    localStorage.setItem(MODEL_PREFIX + p, model);
  } else {
    localStorage.removeItem(MODEL_PREFIX + p);
  }
}
