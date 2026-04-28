import type { Stage1 } from "../lib/api";

interface Props {
  data: Stage1;
}

const PGD_LABELS: Record<string, string> = {
  yearning_preoccupation: "Yearning / preoccupation",
  emotional_numbness: "Emotional numbness",
  disbelief_denial: "Disbelief / denial",
  identity_confusion: "Identity confusion",
  avoidance_withdrawal: "Avoidance / withdrawal",
  bitterness_anger: "Bitterness / anger",
  functional_impairment: "Functional impairment",
};

// PG-13-R per-dimension tiers, mirroring the composite RISK_THRESHOLDS in screener.py.
// Bars are scaled against an absolute max (1.0) so visual length reflects magnitude,
// not rank within the panel.
const PGD_TIERS = [
  { min: 0.65, color: "bg-signal-danger", tone: "text-signal-danger" },
  { min: 0.4, color: "bg-signal-warn", tone: "text-signal-warn" },
  { min: 0.15, color: "bg-ink-700", tone: "text-ink-900" },
  { min: 0, color: "bg-ink-300", tone: "text-ink-500" },
];

function pgdTier(value: number) {
  return PGD_TIERS.find((t) => value >= t.min) ?? PGD_TIERS[PGD_TIERS.length - 1];
}

function Bar({
  value,
  max = 1,
  color = "bg-ink-900",
}: {
  value: number;
  max?: number;
  color?: string;
}) {
  const pct = Math.min(1, Math.max(0, value / max)) * 100;
  return (
    <div className="h-1.5 w-full bg-ink-100 rounded-full overflow-hidden">
      <div className={`h-full ${color}`} style={{ width: `${pct}%` }} />
    </div>
  );
}

function Row({
  label,
  value,
  max = 1,
  color,
  valueTone,
}: {
  label: string;
  value: number;
  max?: number;
  color?: string;
  valueTone?: string;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-ink-700">{label}</span>
        <span className={`font-mono ${valueTone ?? "text-ink-900"}`}>
          {value.toFixed(3)}
        </span>
      </div>
      <Bar value={value} max={max} color={color} />
    </div>
  );
}

export function Stage1Card({ data }: Props) {
  const sentiment = data.sentiment;
  const sentimentLabel =
    sentiment.compound > 0.05
      ? "Positive"
      : sentiment.compound < -0.05
        ? "Negative"
        : "Neutral";

  const emotionEntries = Object.entries(data.emotions).filter(
    ([k, v]) => k !== "dominant" && typeof v === "number"
  ) as [string, number][];
  const dominantEmotion = data.emotions["dominant"] as string | undefined;
  const emotionTopValue = Math.max(0, ...emotionEntries.map(([, v]) => v));
  // Emotion scores are word-share ratios; 0.05 (5% of words) is a strong signal.
  // Hide the dominant label entirely when no emotion clears a faint floor.
  const EMOTION_BAR_MAX = 0.05;
  const EMOTION_DOMINANT_FLOOR = 0.005;
  const showDominant =
    !!dominantEmotion &&
    dominantEmotion !== "none" &&
    emotionTopValue >= EMOTION_DOMINANT_FLOOR;

  const pgdEntries = Object.entries(data.pgd.dimensions);
  const compositeTier = pgdTier(data.pgd.composite_score);

  return (
    <div className="card space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold">Stage 1: linguistic analysis</h2>
        <span className="text-xs text-ink-500">{data.text_length} words</span>
      </div>

      <section>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-700 mb-3">
          Sentiment
        </h3>
        <div className="grid grid-cols-2 gap-x-6 gap-y-2 text-xs">
          <div className="flex justify-between">
            <span className="text-ink-700">Overall</span>
            <span className="font-mono">
              {sentimentLabel} ({sentiment.compound.toFixed(2)})
            </span>
          </div>
          <div className="flex justify-between">
            <span className="text-ink-700">Positive</span>
            <span className="font-mono">{sentiment.positive.toFixed(2)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-ink-700">Negative</span>
            <span className="font-mono">{sentiment.negative.toFixed(2)}</span>
          </div>
          <div className="flex justify-between">
            <span className="text-ink-700">Neutral</span>
            <span className="font-mono">{sentiment.neutral.toFixed(2)}</span>
          </div>
        </div>
        <p className="text-[11px] text-ink-500 mt-3 leading-relaxed">
          VADER's compound score (−1 to +1) is normalized separately from the
          pos/neg/neu ratios — they don't have to agree numerically.
        </p>
      </section>

      <section>
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-700">
            Emotions
          </h3>
          {showDominant ? (
            <span className="text-xs text-ink-500">
              dominant: <span className="text-ink-900">{dominantEmotion}</span>
            </span>
          ) : (
            <span className="text-xs text-ink-500">no clear dominant emotion</span>
          )}
        </div>
        <div className="space-y-2">
          {emotionEntries.map(([k, v]) => (
            <Row key={k} label={k} value={v} max={EMOTION_BAR_MAX} />
          ))}
        </div>
        <p className="text-[11px] text-ink-500 mt-3 leading-relaxed">
          Scores are the share of words matching each emotion lexicon. Bars are
          scaled against an absolute reference of 0.05 (5% of words).
        </p>
      </section>

      <section>
        <div className="flex items-center justify-between mb-1">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-ink-700">
            PG-13-R dimensions
          </h3>
          <span className={`text-xs font-medium ${compositeTier.tone}`}>
            risk: {data.pgd.risk_level}
          </span>
        </div>
        <p className="text-xs text-ink-500 mb-3">
          Composite {data.pgd.composite_score.toFixed(3)} ·{" "}
          {data.pgd.elevated_dimensions.length === 0
            ? "no dimensions elevated"
            : `${data.pgd.elevated_dimensions.length} elevated (> 0.15)`}
        </p>
        <div className="space-y-2">
          {pgdEntries.map(([k, v]) => {
            const tier = pgdTier(v.score);
            return (
              <Row
                key={k}
                label={PGD_LABELS[k] ?? k}
                value={v.score}
                max={1}
                color={tier.color}
                valueTone={tier.tone}
              />
            );
          })}
        </div>
        <p className="text-[11px] text-ink-500 mt-3 leading-relaxed">
          Per-dimension score = (primary + 0.5·secondary marker hits) / words ×
          100 × dimension weight. Bars are scaled against an absolute max of
          1.0; color tiers track the risk thresholds (low &lt; 0.15 ≤ moderate
          &lt; 0.40 ≤ elevated &lt; 0.65 ≤ high). Composite is the unweighted
          mean of the seven dimension scores.
        </p>
      </section>
    </div>
  );
}
