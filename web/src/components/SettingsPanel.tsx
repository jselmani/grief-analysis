import { useState } from "react";
import {
  DEFAULT_MODELS,
  getApiKey,
  getModel,
  setApiKey,
  setModel,
  type Provider,
} from "../lib/storage";

interface Props {
  provider: Provider;
  onProviderChange: (p: Provider) => void;
  onClose: () => void;
}

export function SettingsPanel({ provider, onProviderChange, onClose }: Props) {
  const [anthropicKey, setAnthropicKeyState] = useState(getApiKey("anthropic"));
  const [openaiKey, setOpenaiKeyState] = useState(getApiKey("openai"));
  const [anthropicModel, setAnthropicModelState] = useState(getModel("anthropic"));
  const [openaiModel, setOpenaiModelState] = useState(getModel("openai"));
  const [showAnthropic, setShowAnthropic] = useState(false);
  const [showOpenai, setShowOpenai] = useState(false);

  function save() {
    setApiKey("anthropic", anthropicKey.trim());
    setApiKey("openai", openaiKey.trim());
    setModel("anthropic", anthropicModel.trim());
    setModel("openai", openaiModel.trim());
    onClose();
  }

  return (
    <div className="card space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold">Settings</h2>
        <button onClick={onClose} className="text-xs text-ink-500 hover:text-ink-900">
          Close
        </button>
      </div>

      <div>
        <label className="label">Active provider</label>
        <div className="grid grid-cols-2 gap-2">
          {(["anthropic", "openai"] as Provider[]).map((p) => (
            <button
              key={p}
              onClick={() => onProviderChange(p)}
              className={`btn ${provider === p ? "btn-primary" : ""}`}
            >
              {p === "anthropic" ? "Anthropic" : "OpenAI"}
            </button>
          ))}
        </div>
      </div>

      <div className="space-y-4">
        <div>
          <label className="label flex items-center justify-between">
            <span>Anthropic API key</span>
            <button
              type="button"
              onClick={() => setShowAnthropic((s) => !s)}
              className="text-[10px] normal-case tracking-normal text-ink-500 hover:text-ink-900"
            >
              {showAnthropic ? "hide" : "show"}
            </button>
          </label>
          <input
            className="input font-mono"
            type={showAnthropic ? "text" : "password"}
            placeholder="sk-ant-..."
            value={anthropicKey}
            onChange={(e) => setAnthropicKeyState(e.target.value)}
            autoComplete="off"
          />
          <input
            className="input mt-2 text-xs"
            type="text"
            placeholder={DEFAULT_MODELS.anthropic}
            value={anthropicModel}
            onChange={(e) => setAnthropicModelState(e.target.value)}
          />
        </div>

        <div>
          <label className="label flex items-center justify-between">
            <span>OpenAI API key</span>
            <button
              type="button"
              onClick={() => setShowOpenai((s) => !s)}
              className="text-[10px] normal-case tracking-normal text-ink-500 hover:text-ink-900"
            >
              {showOpenai ? "hide" : "show"}
            </button>
          </label>
          <input
            className="input font-mono"
            type={showOpenai ? "text" : "password"}
            placeholder="sk-..."
            value={openaiKey}
            onChange={(e) => setOpenaiKeyState(e.target.value)}
            autoComplete="off"
          />
          <input
            className="input mt-2 text-xs"
            type="text"
            placeholder={DEFAULT_MODELS.openai}
            value={openaiModel}
            onChange={(e) => setOpenaiModelState(e.target.value)}
          />
        </div>
      </div>

      <p className="text-xs text-ink-500 leading-relaxed">
        Keys are stored in this browser&apos;s localStorage and sent only with
        screening requests to the local API. They are not logged.
      </p>

      <button onClick={save} className="btn btn-primary w-full">
        Save settings
      </button>
    </div>
  );
}
