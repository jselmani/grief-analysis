import { useEffect, useState } from "react";
import { DisclaimerBanner } from "./components/DisclaimerBanner";
import { SettingsPanel } from "./components/SettingsPanel";
import { TextInput } from "./components/TextInput";
import { Stage1Card } from "./components/Stage1Card";
import { Stage2Card } from "./components/Stage2Card";
import { screen, type ScreenResponse } from "./lib/api";
import {
  getApiKey,
  getModel,
  getProvider,
  setProvider as persistProvider,
  type Provider,
} from "./lib/storage";

export default function App() {
  const [provider, setProviderState] = useState<Provider>(getProvider());
  const [showSettings, setShowSettings] = useState(false);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<ScreenResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const apiKey = getApiKey(provider);
  const hasApiKey = apiKey.length > 0;

  function changeProvider(p: Provider) {
    setProviderState(p);
    persistProvider(p);
  }

  useEffect(() => {
    setResult(null);
    setError(null);
  }, [provider]);

  async function onSubmit() {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      const res = await screen({
        text,
        provider,
        api_key: apiKey || undefined,
        model: getModel(provider),
      });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen">
      <header className="border-b border-ink-200">
        <div className="max-w-prose mx-auto px-6 py-6 flex items-baseline justify-between">
          <div>
            <h1 className="text-lg font-semibold tracking-tight">
              Grief Reflection Screener
            </h1>
            <p className="text-xs text-ink-500 mt-0.5">
              Research prototype, AI380S26
            </p>
          </div>
          <button
            onClick={() => setShowSettings((s) => !s)}
            className="text-xs text-ink-700 hover:text-ink-950 underline-offset-4 hover:underline"
          >
            {showSettings ? "Done" : "Settings"} · {provider}
          </button>
        </div>
      </header>

      <main className="max-w-prose mx-auto px-6 py-8 space-y-6">
        <DisclaimerBanner />

        {showSettings && (
          <SettingsPanel
            provider={provider}
            onProviderChange={changeProvider}
            onClose={() => setShowSettings(false)}
          />
        )}

        {!showSettings && (
          <>
            <TextInput
              value={text}
              onChange={setText}
              onSubmit={onSubmit}
              busy={busy}
              hasApiKey={hasApiKey}
            />

            {error && (
              <div className="card border-signal-danger/30">
                <p className="text-sm text-signal-danger font-mono">{error}</p>
              </div>
            )}

            {result && (
              <>
                <Stage1Card data={result.stage1} />
                <Stage2Card
                  text={result.stage2_interpretation}
                  error={result.stage2_error}
                  provider={result.provider}
                  model={result.model}
                  hasApiKey={hasApiKey}
                />
              </>
            )}
          </>
        )}

        <footer className="pt-8 pb-12 text-center text-xs text-ink-500">
          All analysis runs locally. API keys stay in your browser.
        </footer>
      </main>
    </div>
  );
}
