import { useMemo } from "react";

interface Props {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  busy: boolean;
  hasApiKey: boolean;
}

const MIN_WORDS = 10;

export function TextInput({ value, onChange, onSubmit, busy, hasApiKey }: Props) {
  const wordCount = useMemo(
    () => (value.trim() ? value.trim().split(/\s+/).length : 0),
    [value]
  );
  const tooShort = wordCount < MIN_WORDS;

  return (
    <div className="card space-y-4">
      <div>
        <label className="label" htmlFor="reflection">
          Your reflection
        </label>
        <textarea
          id="reflection"
          className="input min-h-[200px] resize-y leading-relaxed"
          placeholder="Write freely. Whatever comes to mind about your loss, your feelings, how you're getting through the days."
          value={value}
          onChange={(e) => onChange(e.target.value)}
          disabled={busy}
        />
        <div className="mt-2 flex items-center justify-between text-xs text-ink-500">
          <span>{wordCount} words {tooShort && `(need ${MIN_WORDS}+)`}</span>
          {!hasApiKey && (
            <span className="text-ink-700">
              No API key set; Stage 2 interpretation will be skipped.
            </span>
          )}
        </div>
      </div>
      <button
        onClick={onSubmit}
        disabled={busy || tooShort}
        className="btn btn-primary w-full"
      >
        {busy ? "Analyzing…" : "Analyze"}
      </button>
    </div>
  );
}
