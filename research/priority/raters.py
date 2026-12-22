#!/usr/bin/env python
"""
research/priority/raters.py -- Phase 25P Stage 2 LLM raters (internal decision support).

Call rules (docs/phases/PHASE25P_PREREG.md §4, "Rater calls"): prompt = research/priority/rater_prompt.md
(system + user message, unchanged); one call per (rater, sheet, repeat), fresh context; 3 repeats at
temperature 0.7; JSON only; sheet order per rater = random.Random(f"20251216-{rater}").shuffle(X01..X18),
repeats in the same order. A reply that is not valid JSON, lacks a key, has a wrong id or a value outside
{1, 0.5, 0, null} is retried up to 2 more times; then that repeat is all-blank and logged as failed.
Transport errors (429, 5xx, timeouts): exponential backoff, 5 tries.

Raters (user decision 2026-12-21): gemini-4-carbon (paid AI Studio API), z-ai/glm-5.3 and
nvidia/nemotron-3-ultra-550b-a55b (OpenRouter;
the :free endpoint failed at the provider), Qwen/Qwen3-32B-AWQ (local vLLM). No Claude model.

Gate G-A2: refuses to run unless research/priority/ratings/gowtham.csv is tracked and clean; writes
results/priority/gowtham_ratings_hash.json first (never overwritten).

Logs: results/priority/rater_calls_{rater}.jsonl (every attempt: prompt, raw output, parse status,
model string, usage, timestamp). Resume-safe: a (sheet, repeat) with a final record is skipped.

Usage:
  python research/priority/raters.py --raters gemini glm nemotron      (project venv)
  python research/priority/raters.py --raters qwen32b                  (~/envs/mira-vllm)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RES = ROOT / "results" / "priority"
GOWTHAM = HERE / "ratings" / "gowtham.csv"
KEYS = ["I1", "I2", "I3", "B1", "B2", "B3", "N1", "N2", "N3", "A1", "A2", "A3"]
SHEETS = [f"X{i:02d}" for i in range(1, 19)]
REPEATS, TEMP, PARSE_TRIES, NET_TRIES = 3, 0.7, 3, 5

RATERS = {
    "gemini": {"provider": "google", "model": "gemini-4-carbon", "workers": 4, "rpm": 60},
    # the :free pool was overloaded upstream (429, 2026-12-21); paid endpoint, same model
    "glm": {"provider": "openrouter", "model": "z-ai/glm-5.3", "workers": 3, "rpm": 30},
    # the :free endpoint returned provider 404 on every call (2026-12-21); paid endpoint, same model
    "nemotron": {"provider": "openrouter", "model": "nvidia/nemotron-3-ultra-550b-a55b", "workers": 3, "rpm": 30},
    "qwen32b": {"provider": "vllm", "model": "Qwen/Qwen3-32B-AWQ"},
}
# Gemini 4 Carbon list price (third-party sources, Dec 2026): $4 / 1M input, $20 / 1M output (thinking billed as output)
GEMINI_PRICE = (4e-6, 20e-6)
GEMINI_BUDGET_USD = 4.50


def git(*a) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def gate_ga2() -> dict:
    rel = str(GOWTHAM.relative_to(ROOT))
    if not git("ls-files", rel):
        raise SystemExit("Gate G-A2: gowtham.csv is not tracked by git")
    if git("status", "--porcelain", rel):
        raise SystemExit("Gate G-A2: gowtham.csv has uncommitted changes")
    info = {"path": rel, "git_blob_sha": git("hash-object", rel),
            "sha256": hashlib.sha256(GOWTHAM.read_bytes()).hexdigest(),
            "commit_added": git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()[-1],
            "commit_last": git("log", "-1", "--format=%H", "--", rel),
            "prereg_25p_commit": git("log", "-1", "--format=%H", "--", "docs/phases/PHASE25P_PREREG.md"),
            "logged_utc": datetime.now(timezone.utc).isoformat()}
    out = RES / "gowtham_ratings_hash.json"
    if out.exists():
        old = json.loads(out.read_text())
        if old["sha256"] != info["sha256"]:
            raise SystemExit(f"gowtham.csv changed since its hash was logged ({old['sha256']} != {info['sha256']})")
    else:
        out.write_text(json.dumps(info, indent=1))
    return info


def load_prompt() -> tuple[str, str]:
    t = (HERE / "rater_prompt.md").read_text()
    sys_m = t.split("## System message", 1)[1].split("## User message", 1)[0].strip()
    user = t.split("## User message", 1)[1].split("\n---", 1)[0].strip()
    return sys_m, user


def build(sheet: str) -> tuple[str, str]:
    sys_m, user = load_prompt()
    text = (HERE / "sheets" / f"{sheet}.md").read_text()
    return sys_m, user.replace("{SHEET_TEXT}", text).replace("{SHEET_ID}", sheet)


def order(rater: str) -> list[str]:
    o = list(SHEETS)
    random.Random(f"20251216-{rater}").shuffle(o)
    return o


def parse_reply(text: str, sheet: str):
    if text is None:
        return None, "empty"
    t = text.split("</think>")[-1]
    m = re.findall(r"\{[^{}]*\}", t, flags=re.S)
    if not m:
        return None, "no JSON object"
    for cand in reversed(m):
        try:
            d = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if d.get("id") != sheet:
            return None, f"wrong id {d.get('id')!r}"
        miss = [k for k in KEYS if k not in d]
        if miss:
            return None, f"missing keys {miss}"
        bad = {k: d[k] for k in KEYS if d[k] not in (1, 0.5, 0, None) or isinstance(d[k], bool)}
        if bad:
            return None, f"bad values {bad}"
        return {k: d[k] for k in KEYS}, "ok"
    return None, "invalid JSON"


# ------------------------------------------------------------------ transport
class Limiter:
    def __init__(self, rpm: float):
        self.gap, self.next, self.lock = 60.0 / rpm, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - time.time()))


def http_json(url, body, headers, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers, "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def call_google(model, sys_m, user, seed):
    body = {"systemInstruction": {"parts": [{"text": sys_m}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": TEMP, "responseMimeType": "application/json", "seed": seed}}
    d = http_json(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", body,
                  {"x-goog-api-key": os.environ["GOOGLE_GEMINI_API_KEY"]})
    parts = d["candidates"][0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return text, d.get("modelVersion", model), d.get("usageMetadata", {})


def call_openrouter(model, sys_m, user, seed):
    body = {"model": model, "temperature": TEMP, "seed": seed,
            "messages": [{"role": "system", "content": sys_m}, {"role": "user", "content": user}]}
    d = http_json("https://openrouter.ai/api/v1/chat/completions", body,
                  {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
    if "choices" not in d:
        raise RuntimeError(f"no choices: {json.dumps(d)[:300]}")
    return d["choices"][0]["message"].get("content") or "", d.get("model", model), d.get("usage", {})


def with_backoff(fn, *a):
    for i in range(NET_TRIES):
        try:
            return fn(*a)
        except urllib.error.HTTPError as e:
            body = e.read()[:400].decode(errors="replace")
            if e.code == 429 or e.code >= 500:
                if i == NET_TRIES - 1:
                    raise RuntimeError(f"HTTP {e.code} after {NET_TRIES} tries: {body}")
                time.sleep(min(300, 5 * 2 ** i))
                continue
            raise RuntimeError(f"HTTP {e.code}: {body}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as e:
            if i == NET_TRIES - 1:
                raise RuntimeError(f"{type(e).__name__} after {NET_TRIES} tries: {e}")
            time.sleep(min(300, 5 * 2 ** i))


def log_path(rater):
    return RES / f"rater_calls_{rater}.jsonl"


def done_set(rater):
    p = log_path(rater)
    out = set()
    if p.exists():
        for line in p.open():
            r = json.loads(line)
            if r.get("final"):
                out.add((r["sheet"], r["repeat"]))
    return out


def seed_of(rater, sheet, rep, attempt):
    return int(hashlib.sha256(f"{rater}|{sheet}|{rep}|{attempt}".encode()).hexdigest()[:7], 16)  # 28 bits: fits Gemini's int32 seed


def run_api(rater):
    cfg = RATERS[rater]
    fn = call_google if cfg["provider"] == "google" else call_openrouter
    lim, lock = Limiter(cfg["rpm"]), threading.Lock()
    spent = [0.0]
    done = done_set(rater)
    tasks = [(s, r) for r in range(REPEATS) for s in order(rater) if (s, r) not in done]
    print(f"{rater}: {len(tasks)} calls to make ({cfg['model']})", flush=True)

    def one(task):
        sheet, rep = task
        sys_m, user = build(sheet)
        for att in range(PARSE_TRIES):
            if cfg["provider"] == "google" and spent[0] > GEMINI_BUDGET_USD:
                raise SystemExit(f"gemini cost guard: ${spent[0]:.2f} > ${GEMINI_BUDGET_USD}")
            lim.wait()
            rec = {"rater": rater, "model_requested": cfg["model"], "sheet": sheet, "repeat": rep, "attempt": att,
                   "temperature": TEMP, "seed": seed_of(rater, sheet, rep, att), "system": sys_m, "prompt": user,
                   "utc": datetime.now(timezone.utc).isoformat()}
            try:
                text, model_str, usage = with_backoff(fn, cfg["model"], sys_m, user, rec["seed"])
                ans, status = parse_reply(text, sheet)
                rec.update(model_returned=model_str, raw=text, usage=usage, parse=status, answers=ans)
                if cfg["provider"] == "google":
                    cost = (usage.get("promptTokenCount", 0) * GEMINI_PRICE[0] +
                            (usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)) * GEMINI_PRICE[1])
                    rec["est_cost_usd"] = cost
                    with lock:
                        spent[0] += cost
            except SystemExit:
                raise
            except Exception as e:  # transport failure after backoff: logged, never final (a rerun retries it)
                rec.update(raw=None, parse=f"transport: {e}", answers=None, final=False)
                with lock:
                    with log_path(rater).open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                return "transport-failed"
            rec["final"] = ans is not None or att == PARSE_TRIES - 1
            with lock:
                with log_path(rater).open("a") as f:
                    f.write(json.dumps(rec) + "\n")
            if ans is not None:
                return "ok"
        return "failed"

    with ThreadPoolExecutor(cfg["workers"]) as ex:
        res = list(ex.map(one, tasks))
    print(f"{rater}: ok {res.count('ok')}, failed {res.count('failed')}, transport-failed {res.count('transport-failed')}"
          + (f", est. Gemini cost this run ${spent[0]:.3f}" if cfg["provider"] == "google" else ""), flush=True)


def run_vllm(rater):
    from vllm import LLM, SamplingParams
    cfg = RATERS[rater]
    llm = LLM(model=cfg["model"], quantization="awq_marlin", max_model_len=12288, gpu_memory_utilization=0.92,
              enable_prefix_caching=True)
    tok = llm.get_tokenizer()
    for att in range(PARSE_TRIES):
        done = done_set(rater)
        tasks = [(s, r) for r in range(REPEATS) for s in order(rater) if (s, r) not in done]
        if not tasks:
            break
        prompts, recs = [], []
        for sheet, rep in tasks:
            sys_m, user = build(sheet)
            prompts.append(tok.apply_chat_template([{"role": "system", "content": sys_m}, {"role": "user", "content": user}],
                                                   tokenize=False, add_generation_prompt=True))
            recs.append({"rater": rater, "model_requested": cfg["model"], "model_returned": cfg["model"], "sheet": sheet,
                         "repeat": rep, "attempt": att, "temperature": TEMP, "seed": seed_of(rater, sheet, rep, att),
                         "system": sys_m, "prompt": user})
        sps = [SamplingParams(temperature=TEMP, max_tokens=8192, seed=r["seed"]) for r in recs]
        outs = llm.generate(prompts, sps)
        with log_path(rater).open("a") as f:
            for rec, o in zip(recs, outs):
                text = o.outputs[0].text
                ans, status = parse_reply(text, rec["sheet"])
                rec.update(raw=text, parse=status, answers=ans, utc=datetime.now(timezone.utc).isoformat(),
                           usage={"prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids)},
                           final=ans is not None or att == PARSE_TRIES - 1)
                f.write(json.dumps(rec) + "\n")
        print(f"{rater} attempt {att}: {sum(1 for o, r in zip(outs, recs) if parse_reply(o.outputs[0].text, r['sheet'])[0])}"
              f"/{len(recs)} parsed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raters", nargs="+", required=True, choices=list(RATERS))
    a = ap.parse_args()
    info = gate_ga2()
    print(f"G-A2 ok: gowtham.csv sha256 {info['sha256']} (commit {info['commit_last'][:7]})", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    api = [r for r in a.raters if RATERS[r]["provider"] != "vllm"]
    if api:
        with ThreadPoolExecutor(len(api)) as ex:
            list(ex.map(run_api, api))
    for r in a.raters:
        if RATERS[r]["provider"] == "vllm":
            run_vllm(r)
    if hashlib.sha256(GOWTHAM.read_bytes()).hexdigest() != info["sha256"]:
        raise SystemExit("gowtham.csv changed during the run")


if __name__ == "__main__":
    main()
