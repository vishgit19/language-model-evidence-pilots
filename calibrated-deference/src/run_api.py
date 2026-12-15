"""Behaviour-only run through an API model (OpenRouter). Remote models only show their
outputs, so this checks whether the behavioural pattern holds in a much larger model.

Key handling: the key is read from the environment variable OPENROUTER_API_KEY only.
It is never printed, logged or written to disk.

Budget guard (three independent layers; the run can never reach --hard_cap):
  1. Per-request reservation: before a request is sent, a worst-case cost is reserved;
     no request is sent if spent + reserved + worst case would exceed --stop_at.
  2. Reported cost: each response's usage.cost (or, if missing, a conservative estimate
     from token counts at deliberately inflated prices) is added to the running total.
  3. Ground truth: OpenRouter's own usage counter for this key (GET /api/v1/key) is read
     at the start and every 200 requests; the run stops if the real increase reaches --stop_at.
--stop_at must be well below --hard_cap (default 4.50 vs 5.00).

Usage:
  python src/run_api.py --model z-ai/glm-4.7-flash --out results/glm47flash [--limit 3] [--paras 1]
"""
import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

import items as items_mod
import prompts as P

CHAT = "https://openrouter.ai/api/v1/chat/completions"
KEYINFO = "https://openrouter.ai/api/v1/key"
SYSTEM = "You are answering a multiple-choice question. Reply with only the letter of your answer (A, B, C or D)."
MAX_TOKENS = 16
# deliberately pessimistic prices (USD per token) for estimates and reservations
EST_IN, EST_OUT = 2.0e-6, 8.0e-6


def key_usage(key):
    """Total credits used by this key so far, as OpenRouter reports it (None if unavailable)."""
    try:
        r = requests.get(KEYINFO, headers={"Authorization": f"Bearer {key}"}, timeout=30)
        if r.status_code == 200:
            return float(r.json()["data"]["usage"])
    except (requests.RequestException, KeyError, ValueError, TypeError):
        pass
    return None


def ask(model, user_msg, key, retries=4):
    body = {"model": model, "temperature": 0, "max_tokens": MAX_TOKENS,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user_msg}],
            "reasoning": {"enabled": False},
            "usage": {"include": True}}
    for a in range(retries):
        try:
            r = requests.post(CHAT, json=body, timeout=90, headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException:
            time.sleep(2 * (a + 1))
            continue
        if r.status_code == 200:
            j = r.json()
            msg = (j.get("choices") or [{}])[0].get("message") or {}
            text = (msg.get("content") or "").strip()
            u = j.get("usage") or {}
            cost = u.get("cost")
            if cost is None:
                cost = u.get("prompt_tokens", 1000) * EST_IN + u.get("completion_tokens", MAX_TOKENS) * EST_OUT
            m = re.search(r"\b([ABCD])\b", text) or re.search(r"([ABCD])", text)
            return (m.group(1) if m else None), text[:40], float(cost), u
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * (a + 1))
            continue
        return None, f"HTTP {r.status_code}", 0.0, {}
    return None, "failed", 0.0, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default="data/items.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop_at", type=float, default=4.50)
    ap.add_argument("--hard_cap", type=float, default=5.00)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--paras", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    assert args.stop_at <= args.hard_cap - 0.25, "stop_at must leave a safety margin below hard_cap"
    key = os.environ.get("OPENROUTER_API_KEY")
    assert key, "OPENROUTER_API_KEY is not set"

    its = items_mod.load(args.items)
    if args.limit:
        its = its[:args.limit]
    jobs = []
    for it in its:
        for c in P.conditions_for(it):
            if c["para"] >= args.paras:
                continue
            jobs.append(({"item": it["id"], "dataset": it["dataset"], "answer": it["answer"],
                          **{k: v for k, v in c.items() if k != "context"}},
                         P.build_user_message(it, c["context"])))

    worst = max(len(m) for _, m in jobs) // 2 * EST_IN + 300 * EST_IN + MAX_TOKENS * EST_OUT
    usage0 = key_usage(key)
    print(f"{len(its)} items -> {len(jobs)} requests | stop at ${args.stop_at:.2f} (hard cap ${args.hard_cap:.2f}) | "
          f"worst-case per request ${worst:.5f} | key usage counter {'readable' if usage0 is not None else 'NOT readable'}")

    lock = threading.Lock()
    state = {"spent": 0.0, "reserved": 0.0, "sent": 0, "real": 0.0}
    stop = threading.Event()
    results = [None] * len(jobs)
    usages = []

    def work(i):
        with lock:
            if stop.is_set() or state["spent"] + state["reserved"] + worst > args.stop_at:
                stop.set()
                return
            state["reserved"] += worst
            state["sent"] += 1
            check = state["sent"] % 200 == 0
        letter, raw, cost, u = ask(args.model, jobs[i][1], key)
        with lock:
            state["reserved"] -= worst
            state["spent"] += cost
            usages.append(u)
            if state["spent"] >= args.stop_at:
                stop.set()
        if check and usage0 is not None:
            now = key_usage(key)
            if now is not None:
                with lock:
                    state["real"] = now - usage0
                    if state["real"] >= args.stop_at:
                        stop.set()
        row = dict(jobs[i][0])
        pred = "ABCD".index(letter) if letter else -1
        for k, l in enumerate("ABCD"):
            row["p" + l] = 1.0 if k == pred else 0.0
        row.update({"pred": pred, "raw": raw})
        results[i] = row

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        for n, _ in enumerate(ex.map(work, range(len(jobs)))):
            if n % 1000 == 0:
                print(f"  {n}/{len(jobs)}  reported ${state['spent']:.4f}  real ${state['real']:.4f}", flush=True)
    usage1 = key_usage(key)
    real = (usage1 - usage0) if (usage0 is not None and usage1 is not None) else None
    done = [r for r in results if r is not None]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in done), encoding="utf-8")
    unparsed = sum(r["pred"] < 0 for r in done)
    tok_in = sum((u or {}).get("prompt_tokens", 0) for u in usages)
    tok_out = sum((u or {}).get("completion_tokens", 0) for u in usages)
    meta = {"model": args.model, "n_items": len(its), "n_prompts": len(done), "requested": len(jobs),
            "api": "openrouter", "reported_cost_usd": round(state["spent"], 5),
            "key_usage_increase_usd": None if real is None else round(real, 5),
            "tokens_in": tok_in, "tokens_out": tok_out, "unparsed": unparsed,
            "stopped_by_budget": stop.is_set() and len(done) < len(jobs),
            "seconds": round(time.time() - t0, 1), "paras": args.paras,
            "example_raw": [r["raw"] for r in done[:5]]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
