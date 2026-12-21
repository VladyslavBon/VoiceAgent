"""Load test: N simultaneous synthetic calls (each caller is a bot with its own TTS voice
talking through LiveKit), then latency/outcome stats for exactly those calls.

    uv run python scripts/load_test.py -n 1 2 3 --llm groq

Runs each concurrency level in turn. Watch the limits kick in: the tenant limit
(TENANT_MAX_CONCURRENT_CALLS) answers 429, the worker limit (WORKER_MAX_CONCURRENT_CALLS)
stops accepting jobs.
"""

import argparse
import asyncio
import re
import statistics
import sys
from pathlib import Path
from typing import Any

import httpx

API = "http://localhost:8000"
CALLER = Path(__file__).resolve().parent / "synthetic_call.py"


async def one_call(llm: str, script: str) -> dict[str, Any]:
    proc = await asyncio.create_subprocess_exec(
        sys.executable, str(CALLER), "--script", script, "--llm", llm,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )  # fmt: skip
    out = (await proc.communicate())[0].decode("utf-8", "replace")
    call_id = m.group(1) if (m := re.search(r"call_id=([0-9a-f-]{36})", out)) else None
    if "429" in out and not call_id:
        return {"result": "rejected_429"}
    if not call_id:
        return {"result": "error", "tail": out[-300:]}
    return {"result": "ok", "call_id": call_id}


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


async def level(n: int, llm: str, script: str) -> dict[str, Any]:
    runs = await asyncio.gather(*(one_call(llm, script) for _ in range(n)))
    e2e: list[float] = []
    ttft: list[float] = []
    statuses: list[str] = []
    async with httpx.AsyncClient(base_url=API, timeout=30) as http:
        for r in runs:
            if r["result"] != "ok":
                statuses.append(r["result"])
                continue
            call = (await http.get(f"/calls/{r['call_id']}")).json()
            statuses.append(f"{call['status']}/{call['end_reason']}")
            for e in call["events"]:
                p = e["payload"]
                if e["type"] == "metrics" and p.get("role") == "assistant":
                    if "e2e_latency" in p:
                        e2e.append(p["e2e_latency"])
                    if "llm_node_ttft" in p:
                        ttft.append(p["llm_node_ttft"])
    return {
        "n": n,
        "statuses": statuses,
        "turns": len(e2e),
        "e2e_p50": statistics.median(e2e) if e2e else float("nan"),
        "e2e_p95": pct(e2e, 0.95),
        "ttft_p50": statistics.median(ttft) if ttft else float("nan"),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--llm", default="groq")
    ap.add_argument("--script", default="basic")
    args = ap.parse_args()
    rows = []
    for n in args.n:
        print(f"… {n} concurrent call(s)", flush=True)
        rows.append(await level(n, args.llm, args.script))
        await asyncio.sleep(5)
    print(f"\nllm={args.llm} script={args.script}\n")
    print("| concurrent | e2e p50 | e2e p95 | LLM TTFT p50 | turns | call results |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        results = ", ".join(sorted(set(f"{r['statuses'].count(s)}x {s}" for s in r["statuses"])))
        print(
            f"| {r['n']} | {r['e2e_p50']:.2f} s | {r['e2e_p95']:.2f} s | {r['ttft_p50']:.2f} s "
            f"| {r['turns']} | {results} |"
        )


if __name__ == "__main__":
    asyncio.run(main())
