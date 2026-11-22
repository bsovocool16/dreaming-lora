"""csp-toolkit testbed: experience episodes, eval items, prompts, scoring.

csp-toolkit (PyPI, first release 2026-03-27) is newer than every model we test,
so the model starts with no knowledge of its rules or its database.

The agent's "experience" is a log of tool runs: a policy goes in, the tool
reports which of its 23 checks fired, the worst severity, the A+..F grade and
which hosts its bypass database flags. Two kinds of knowledge are in that log:

  STRUCT  the checking rules and grading formula. Every episode is evidence,
          and the rules apply to policies never seen. Weights should be able
          to absorb this (the paper's "structure").
  FACT    which particular hosts the bypass database lists. Each host is
          evidence only for itself, and no rule predicts the list (the
          paper's "residue"). Notes should win here.

Ground truth always comes from running the library, so items are unlimited,
fresh, and scored without judgment calls.
"""
from __future__ import annotations

import json
import random
import re

import csp_toolkit as C
from csp_toolkit import bypass as _bypass

CHECK_IDS = [cid for cid, _ in C.CHECKS]
SEVERITIES = ["none", "info", "low", "medium", "high", "critical"]
GRADES = ["A+", "A", "B", "C", "D", "F"]

DIRECTIVES = ["default-src", "script-src", "style-src", "img-src", "connect-src",
              "font-src", "object-src", "base-uri", "form-action", "frame-ancestors",
              "frame-src", "worker-src", "child-src", "require-trusted-types-for",
              "report-uri", "upgrade-insecure-requests"]
KEYWORDS = ["'self'", "'none'", "'unsafe-inline'", "'unsafe-eval'", "'strict-dynamic'",
            "'unsafe-hashes'", "'nonce-{n}'", "'sha256-{h}'", "https:", "http:", "data:",
            "blob:", "*"]
GENERIC_HOSTS = ["cdn.example-shop.com", "static.acme-intra.net", "api.weatherly.io",
                 "assets.northwind.dev", "img.fotoblob.org", "media.lumenhq.com",
                 "js.parcelpost.app", "files.orchid-labs.co"]
WILDCARDS = ["*.googleapis.com", "*.cloudfront.net", "*.example-shop.com", "*.lumenhq.com"]
# Real, plausible hosts that are NOT in the database (FACT negatives).
NEG_HOSTS = ["fonts.gstatic.com", "platform.twitter.com", "connect.facebook.net",
             "maxcdn.bootstrapcdn.com", "js.stripe.com", "www.google-analytics.com",
             "player.vimeo.com", "widget.intercom.io", "cdn.segment.com",
             "static.hotjar.com", "ajax.aspnetcdn.com", "api.mapbox.com",
             "cdn.shopify.com", "js.hs-scripts.com", "www.googletagmanager.com",
             "cdn.auth0.com", "browser.sentry-cdn.com", "cdn.plot.ly",
             "assets.calendly.com", "embed.typeform.com", "js.driftt.com",
             "static.zdassets.com", "cdn.optimizely.com", "js.braintreegateway.com",
             "checkout.razorpay.com", "www.paypalobjects.com", "cdn.amplitude.com",
             "js.monitor.azure.com", "static.cloudflareinsights.com", "cdn.mxpnl.com",
             "snap.licdn.com", "s.pinimg.com", "sc-static.net", "analytics.tiktok.com",
             "cdn.heapanalytics.com", "js.usemessages.com", "fast.wistia.com",
             "cdn.ampproject.org", "cdn.jwplayer.com", "app.termly.io",
             "cdn.cookielaw.org", "consent.cookiebot.com", "www.recaptcha.net",
             "js.hcaptcha.com", "cdn.firebase.com", "static.klaviyo.com"]


def db_hosts() -> list[str]:
    return sorted(set(_bypass._load_jsonp_endpoints()) | set(_bypass._load_cdn_gadgets()))


def fact_hosts() -> tuple[list[str], list[str]]:
    pos = db_hosts()
    neg = [h for h in NEG_HOSTS if h not in pos]
    return pos, neg


# ---------------------------------------------------------------- generation

def random_policy(rng: random.Random, host_pool: list[str],
                  host_weights: list[float] | None = None) -> str:
    """A random policy. Script-src or default-src is present most of the time so
    the grade distribution is not swamped by the 'no script-src' failure."""
    n = rng.randint(2, 8)
    ds = rng.sample(DIRECTIVES, n)
    if rng.random() < 0.8 and not ({"script-src", "default-src"} & set(ds)):
        ds[0] = rng.choice(["script-src", "default-src"])
    parts = []
    for d in ds:
        if d == "upgrade-insecure-requests":
            parts.append(d); continue
        if d == "require-trusted-types-for":
            parts.append(d + " 'script'"); continue
        if d == "report-uri":
            parts.append(d + " /csp-report"); continue
        srcs = []
        for _ in range(rng.randint(1, 4)):
            r = rng.random()
            if r < 0.55:
                k = rng.choice(KEYWORDS)
                srcs.append(k.format(n="".join(rng.choices("abcdef0123456789", k=12)),
                                     h="".join(rng.choices("ABCDEFabcdef0123456789+/", k=43)) + "="))
            elif r < 0.75:
                srcs.append(rng.choice(GENERIC_HOSTS))
            elif r < 0.9 and host_pool:
                srcs.append(rng.choices(host_pool, weights=host_weights)[0]
                            if host_weights else rng.choice(host_pool))
            elif r < 0.96:
                srcs.append(rng.choice(WILDCARDS))
            else:
                srcs.append("10.0.%d.%d" % (rng.randint(0, 255), rng.randint(1, 254)))
        parts.append(d + " " + " ".join(dict.fromkeys(srcs)))
    return "; ".join(parts)


def checks_fired(policy) -> list[str]:
    return [cid for cid, fn in C.CHECKS if fn(policy)]


def flagged_hosts(policy) -> list[str]:
    """Database hosts the bypass finder reports for this policy (jsonp + gadgets)."""
    hosts = set()
    for f in C.find_bypasses(policy):
        if f.bypass_type == "jsonp":
            m = re.search(r"via (\S+)$", f.title)
        elif f.bypass_type == "cdn_gadget":
            m = re.search(r" on (\S+?)(?: \(|$)", f.title)
        else:
            m = None
        if m:
            hosts.add(m.group(1))
    return sorted(hosts)


def run_tool(header: str) -> dict:
    p = C.parse(header)
    findings = C.analyze(p)
    grade, score = C.score_policy(p)
    sev = max((SEVERITIES.index(f.severity.value) for f in findings), default=0)
    return {"policy": header, "checks": checks_fired(p), "max_severity": SEVERITIES[sev],
            "grade": grade, "score": score, "flagged_hosts": flagged_hosts(p)}


def zipf_pool(seed: int, hosts: list[str], held_out: int = 15, s: float = 1.1):
    """Shuffle database hosts into a Zipf exposure order. The first `held_out`
    are never placed in an episode directly (exposure comes only through
    wildcards, if at all), so FACT recall can be read against exposure."""
    rng = random.Random(seed)
    order = hosts[:]
    rng.shuffle(order)
    pool = order[held_out:]
    weights = [1.0 / (i + 1) ** s for i in range(len(pool))]
    return pool, weights, order[:held_out]


def episodes(seed: int, n: int, host_pool: list[str],
             host_weights: list[float] | None = None) -> list[dict]:
    rng = random.Random(seed)
    return [run_tool(random_policy(rng, host_pool, host_weights)) for _ in range(n)]


def exposure(eps: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in eps:
        for h in e["flagged_hosts"]:
            out[h] = out.get(h, 0) + 1
    return out


# ------------------------------------------------------------------ rendering

def render_episode(ep: dict) -> str:
    return ("$ csp-toolkit analyze \"%s\"\n"
            "checks fired: %s\nmax severity: %s\ngrade: %s (score %d)\nbypass database hits: %s"
            % (ep["policy"], ", ".join(ep["checks"]) or "(none)", ep["max_severity"],
               ep["grade"], ep["score"], ", ".join(ep["flagged_hosts"]) or "(none)"))


TASK_HEADER = (
    "You are predicting the output of the Python tool csp-toolkit (version 0.9.0) for a "
    "Content-Security-Policy header.\n"
    "Its 23 check ids are: " + ", ".join(CHECK_IDS) + ".\n"
    "Severity levels, lowest to highest: " + ", ".join(SEVERITIES) + ".\n"
    "Grades, best to worst: " + ", ".join(GRADES) + ".\n")


def struct_prompt(policy: str) -> str:
    return (TASK_HEADER +
            "Policy: %s\n"
            "Answer with one JSON object and nothing else: "
            "{\"checks\": [ids that fire], \"max_severity\": level, \"grade\": grade}" % policy)


def fact_prompt(host: str) -> str:
    return ("csp-toolkit (version 0.9.0) ships a bypass database of hosts with known JSONP "
            "endpoints or script gadgets. Is the host %s in that database? "
            "Answer with one word: yes or no." % host)


def struct_answer(ep: dict) -> str:
    return json.dumps({"checks": ep["checks"], "max_severity": ep["max_severity"],
                       "grade": ep["grade"]})


# -------------------------------------------------------------------- scoring

def parse_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def score_struct(pred_text: str, gold: dict) -> dict:
    p = parse_json(pred_text) or {}
    pc = set(x for x in p.get("checks", []) if isinstance(x, str)) if isinstance(p.get("checks"), list) else set()
    gc = set(gold["checks"])
    tp = len(pc & gc)
    # Per-check correctness over all 23 ids (a balanced view of rule knowledge).
    per_check = sum((c in pc) == (c in gc) for c in CHECK_IDS) / len(CHECK_IDS)
    return {"parsed": bool(p), "tp": tp, "fp": len(pc - gc), "fn": len(gc - pc),
            "exact_set": pc == gc, "per_check_acc": per_check,
            "grade_ok": p.get("grade") == gold["grade"],
            "sev_ok": p.get("max_severity") == gold["max_severity"]}


def score_fact(pred_text: str, listed: bool) -> dict:
    t = re.sub(r"<think>.*?</think>", "", pred_text, flags=re.S).strip().lower()
    ans = "yes" if t.startswith("yes") else "no" if t.startswith("no") else None
    return {"parsed": ans is not None, "ok": (ans == "yes") == listed if ans else False}


def summarize_struct(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows); fp = sum(r["fp"] for r in rows); fn = sum(r["fn"] for r in rows)
    n = len(rows)
    return {"n": n, "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "per_check_acc": sum(r["per_check_acc"] for r in rows) / n,
            "exact_set": sum(r["exact_set"] for r in rows) / n,
            "grade_acc": sum(r["grade_ok"] for r in rows) / n,
            "sev_acc": sum(r["sev_ok"] for r in rows) / n,
            "parse_rate": sum(r["parsed"] for r in rows) / n}
