"""
JSON API for the two-stage grief screening pipeline.

Endpoints:
    GET  /api/health
    POST /api/screen   body: {text, provider, api_key?, model?}
"""

import os
import sys

from flask import Flask, jsonify, request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from screener import SYSTEM_PROMPT, build_stage2_prompt, run_stage1  # noqa: E402

app = Flask(__name__)

DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-4-5-20250929",
    "openai": "gpt-4o-mini",
}


@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def call_anthropic(system_prompt, user_prompt, api_key, model):
    from anthropic import Anthropic

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


def call_openai(system_prompt, user_prompt, api_key, model):
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/api/screen", methods=["POST", "OPTIONS"])
def screen():
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    provider = (data.get("provider") or "anthropic").lower()
    api_key = data.get("api_key")
    model = data.get("model") or DEFAULT_MODELS.get(provider)

    if not text:
        return jsonify({"error": "No text provided"}), 400
    if len(text.split()) < 10:
        return jsonify({"error": "Please provide at least a few sentences"}), 400
    if provider not in DEFAULT_MODELS:
        return jsonify({"error": f"Unknown provider: {provider}"}), 400

    stage1 = run_stage1(text)
    result = {
        "stage1": stage1,
        "stage2_interpretation": None,
        "provider": provider,
        "model": model,
    }

    if api_key:
        try:
            user_prompt = build_stage2_prompt(text, stage1)
            if provider == "anthropic":
                result["stage2_interpretation"] = call_anthropic(
                    SYSTEM_PROMPT, user_prompt, api_key, model
                )
            else:
                result["stage2_interpretation"] = call_openai(
                    SYSTEM_PROMPT, user_prompt, api_key, model
                )
        except Exception as e:
            result["stage2_error"] = str(e)

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"Grief Screener API listening on http://localhost:{port}")
    app.run(debug=False, port=port, host="127.0.0.1")
