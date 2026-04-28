import { useMemo } from "react";
import { marked } from "marked";

interface Props {
  text: string | null;
  error?: string;
  provider: string;
  model: string;
  hasApiKey: boolean;
}

export function Stage2Card({ text, error, provider, model, hasApiKey }: Props) {
  const html = useMemo(() => (text ? marked.parse(text) : ""), [text]);

  if (!hasApiKey) {
    return (
      <div className="card">
        <h2 className="text-base font-semibold mb-2">Stage 2: LLM interpretation</h2>
        <p className="text-sm text-ink-700">
          Add an API key in Settings to generate a written interpretation of
          this text.
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="card border-signal-danger/30">
        <h2 className="text-base font-semibold mb-2">Stage 2 error</h2>
        <p className="text-sm text-signal-danger font-mono">{error}</p>
      </div>
    );
  }

  return (
    <div className="card space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold">Stage 2: LLM interpretation</h2>
        <span className="text-xs text-ink-500 font-mono">
          {provider} · {model}
        </span>
      </div>
      <div
        className="markdown"
        dangerouslySetInnerHTML={{ __html: html as string }}
      />
    </div>
  );
}
