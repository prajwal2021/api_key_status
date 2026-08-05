#!/usr/bin/env python3
"""Web dashboard for API key probing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from flask import Flask, jsonify, render_template, request

from check_keys import probe_one_key, probe_result_to_api_dict

app = Flask(__name__)


def parse_keys_blob(text: str) -> list[str]:
    lines = text.replace(",", "\n").splitlines()
    keys: list[str] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        keys.append(s)
    return keys


@app.route("/")
def index():
    return render_template("index.html")


@app.post("/api/check")
def api_check():
    data = request.get_json(silent=True) or {}
    raw = data.get("keys")
    if raw is None:
        return jsonify({"error": "Missing 'keys' (string or array)"}), 400
    if isinstance(raw, list):
        keys = [str(k).strip() for k in raw if str(k).strip()]
    else:
        keys = parse_keys_blob(str(raw))
    if not keys:
        return jsonify({"error": "No keys to check"}), 400
    jobs = int(data.get("jobs", 4) or 4)
    jobs = max(1, min(jobs, 16))
    verbose = bool(data.get("verbose", False))

    if jobs <= 1 or len(keys) == 1:
        results = [probe_result_to_api_dict(probe_one_key(k, verbose), k) for k in keys]
    else:
        with ThreadPoolExecutor(max_workers=min(jobs, len(keys))) as ex:
            futures = [ex.submit(probe_one_key, k, verbose) for k in keys]
            results = [
                probe_result_to_api_dict(f.result(), keys[i]) for i, f in enumerate(futures)
            ]

    return jsonify({"results": results})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=True)
