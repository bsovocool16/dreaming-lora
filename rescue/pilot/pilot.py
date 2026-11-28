"""Pilot: does consolidating tool experience into weights beat notes, and for what?

One subject model reads N logged runs of csp-toolkit (a library newer than the
model). Then it must predict the tool's behaviour on fresh policies (STRUCT:
rules) and answer whether specific hosts are in the tool's database (FACT:
contingent facts). Memory arms:

  base          no memory
  knn@B         notes: BM25-retrieved raw episodes, up to B tokens of context
  rules         notes: a rules document the model itself wrote from the episodes
  rules+knn@B   both
  replay        weights: LoRA trained on the raw episode log
  dream         weights: LoRA trained on the model's own "dreams" about the log
                (restated facts, stated rules, worked predictions on new policies
                it invents). Self-generated, never checked against the tool.
  dream+rules   both

Stages run as separate processes so vLLM and training never share the GPU:
  python pilot.py data     --out RUN            (CPU: episodes + eval items)
  python pilot.py notes    --out RUN            (vLLM: write rules docs)
  python pilot.py dreams   --out RUN            (vLLM: write dreams)
  python pilot.py train    --out RUN --arm A    (peft: replay / dream LoRAs)
  python pilot.py eval     --out RUN            (vLLM: every arm, every N)
  python pilot.py report   --out RUN
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "testbed"))
import cspbed as B  # noqa: E402

MODEL = os.environ.get("PILOT_MODEL", "Qwen/Qwen3-4B-Instruct-2507")
NS = [int(x) for x in os.environ.get("PILOT_NS", "64,256,1024,4096").split(",")]
N_STRUCT_EVAL = int(os.environ.get("PILOT_N_EVAL", "300"))
BUDGETS = [int(x) for x in os.environ.get("PILOT_BUDGETS", "4000,16000,64000").split(",")]
SEED = int(os.environ.get("PILOT_SEED", "0"))
LORA_RANK = 16
RULES_WORDS = 1500


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def jload(path):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------ data

def stage_data(out: Path):
    pos, neg = B.fact_hosts()
    pool, weights, held_out = B.zipf_pool(SEED, pos)
    # One long experience stream; the N-episode archive is its first N runs,
    # so smaller archives are prefixes of larger ones (a lifetime, sampled).
    stream = B.episodes(1000 + SEED, max(NS), pool, weights)
    jdump({"episodes": stream, "pool": pool, "weights": weights, "held_out": held_out,
           "pos": pos, "neg": neg}, out / "data.json")
    # Fresh eval policies from a different seed. Same generator, never in any archive.
    ev = B.episodes(2000 + SEED, N_STRUCT_EVAL, pool, weights)
    facts = [{"host": h, "listed": True} for h in pos] + [{"host": h, "listed": False} for h in neg]
    jdump({"struct": ev, "fact": facts}, out / "eval.json")
    print("episodes", len(stream), "eval struct", len(ev), "fact", len(facts))


# ------------------------------------------------------------- helpers

def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)


def chat(tok, user: str, system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    # Hybrid Qwen3 models think by default; every arm answers directly.
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def llm(max_len=131072, lora=False):
    from vllm import LLM
    return LLM(model=MODEL, max_model_len=max_len, gpu_memory_utilization=0.88,
               enable_lora=lora, max_lora_rank=LORA_RANK, max_loras=1, seed=SEED,
               enable_prefix_caching=True)


def generate(engine, prompts, max_tokens=512, temperature=0.0, lora_path=None, n=1):
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, n=n, seed=SEED)
    kw = {}
    if lora_path:
        from vllm.lora.request import LoRARequest
        kw["lora_request"] = LoRARequest(Path(lora_path).name, abs(hash(lora_path)) % 10**6 + 1,
                                         str(lora_path))
    outs = engine.generate(prompts, sp, **kw)
    return [[c.text for c in o.outputs] if n > 1 else o.outputs[0].text for o in outs]


# ------------------------------------------------------------- notes arm

RULES_PROMPT = """You maintain a notes document about the behaviour of the tool csp-toolkit, \
which you are learning from logs of its runs. Your notes will be your only memory of these \
logs later, when you must predict the tool's output on new policies and answer which hosts \
are in its bypass database.

Current notes:
<notes>
{notes}
</notes>

New log entries:
<logs>
{logs}
</logs>

Rewrite the notes so they capture everything useful from the old notes and the new logs: \
the rules for when each check fires, how severity and grade are decided, and every host \
seen in "bypass database hits". Keep it under {words} words. Output only the new notes."""


def stage_notes(out: Path, batch=64):
    d = jload(out / "data.json")
    tok = tokenizer()
    eng = llm(max_len=32768)
    notes, done = "(empty)", 0
    for n in sorted(NS):
        eps = d["episodes"][done:n]
        for i in range(0, len(eps), batch):
            logs = "\n\n".join(B.render_episode(e) for e in eps[i:i + batch])
            p = chat(tok, RULES_PROMPT.format(notes=notes, logs=logs, words=RULES_WORDS))
            notes = generate(eng, [p], max_tokens=3000)[0].strip()
        done = n
        (out / "notes").mkdir(exist_ok=True)
        (out / "notes" / f"rules_{n}.txt").write_text(notes)
        print("rules doc for N=%d: %d words" % (n, len(notes.split())))


# ------------------------------------------------------------- dream arm

DREAM_PROMPT = """Below are logs of runs of the tool csp-toolkit. Study them, then write \
training material that would teach someone who never sees these logs to (a) predict the \
tool's output on NEW policies and (b) know which hosts are in the tool's bypass database.

<logs>
{logs}
</logs>

Write {k} items. Each item is a question and its answer, in this exact form:
Q: <question>
A: <answer>

Mix three kinds: questions about whether a specific host is in the bypass database (use \
hosts from the logs, and say no for hosts that never appear as hits); questions asking \
for a rule (when does a given check fire? what makes the grade worse?); and invented NEW \
policies with the full predicted output, as JSON {{"checks": [...], "max_severity": ..., \
"grade": ...}}, reasoning from the patterns in the logs. Output only the items."""


def parse_qa(text: str):
    items, q, a = [], None, []
    for line in text.splitlines():
        if line.startswith("Q:"):
            if q is not None and a:
                items.append((q, "\n".join(a).strip()))
            q, a = line[2:].strip(), []
        elif line.startswith("A:") and q is not None:
            a = [line[2:].strip()]
        elif q is not None and a:
            a.append(line)
    if q is not None and a:
        items.append((q, "\n".join(a).strip()))
    return [(q, a) for q, a in items if q and a]


def stage_dreams(out: Path, batch=32, k=24, samples=2):
    """Dreams for each archive prefix. Each batch of episodes is dreamed about
    `samples` times at temperature 0.8, so dream volume scales with N."""
    d = jload(out / "data.json")
    tok = tokenizer()
    eng = llm(max_len=32768)
    eps = d["episodes"][:max(NS)]
    prompts, owners = [], []
    for i in range(0, len(eps), batch):
        logs = "\n\n".join(B.render_episode(e) for e in eps[i:i + batch])
        prompts.append(chat(tok, DREAM_PROMPT.format(logs=logs, k=k)))
        owners.append(i)
    texts = generate(eng, prompts, max_tokens=4000, temperature=0.8, n=samples)
    dreams = []
    for i, ts in zip(owners, texts):
        for t in ts:
            for q, a in parse_qa(t):
                dreams.append({"first_episode": i, "q": q, "a": a})
    jdump(dreams, out / "dreams.json")
    print("dream items", len(dreams))


# ------------------------------------------------------------- training

def train_examples(out: Path, arm: str, n: int):
    """Returns (prompt, completion) pairs; the loss is on the completion only."""
    d = jload(out / "data.json")
    eps = d["episodes"][:n]
    if arm == "replay":
        # The raw log, as the agent saw it: the command is the prompt, the tool
        # output is what gets learned.
        ex = []
        for e in eps:
            text = B.render_episode(e)
            head, _, rest = text.partition("\n")
            ex.append((head + "\n", rest))
        return ex
    if arm == "replaymatched":
        # Control for "more data = more optimizer steps": the smallest archive,
        # repeated so the run takes as many steps as replay on n episodes.
        base = train_examples(out, "replay", min(NS))
        reps = math.ceil(n / len(base))
        return (base * reps)[:n]
    if arm == "dream":
        dreams = [x for x in jload(out / "dreams.json") if x["first_episode"] < n]
        return [(x["q"], x["a"]) for x in dreams]
    raise ValueError(arm)


def stage_train(out: Path, arm: str, epochs=2, lr=1e-4, bsz=8, max_len=1024):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    tok = tokenizer()
    for n in NS:
        dest = out / "lora" / f"{arm}_{n}"
        if (dest / "adapter_config.json").exists() or (arm == "replaymatched" and n == min(NS)):
            continue
        ex = train_examples(out, arm, n)
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=LORA_RANK, lora_alpha=2 * LORA_RANK, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        seqs = []
        for prompt, comp in ex:
            p_ids = tok(chat(tok, prompt), add_special_tokens=False)["input_ids"]
            c_ids = tok(comp + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p_ids + c_ids)[:max_len]
            labels = ([-100] * len(p_ids) + c_ids)[:max_len]
            seqs.append((ids, labels))
        # Equal optimizer steps per token would favour no arm; we fix epochs instead
        # and record steps so the comparison is explicit.
        steps_per_epoch = math.ceil(len(seqs) / bsz)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
        total = epochs * steps_per_epoch
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / total))
        rng = random.Random(SEED)
        model.train()
        step, losses = 0, []
        for _ in range(epochs):
            order = list(range(len(seqs)))
            rng.shuffle(order)
            for b0 in range(0, len(order), bsz):
                batch = [seqs[i] for i in order[b0:b0 + bsz]]
                L = max(len(x[0]) for x in batch)
                ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in batch]).cuda()
                lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch]).cuda()
                att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch]).cuda()
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                losses.append(loss.item()); step += 1
        model.save_pretrained(dest)
        jdump({"arm": arm, "n": n, "examples": len(seqs), "steps": step,
               "loss_first": losses[:5], "loss_last": losses[-5:]}, dest / "train_log.json")
        print(arm, n, "examples", len(seqs), "steps", step, "final loss", sum(losses[-10:]) / max(1, len(losses[-10:])))
        del model, opt
        torch.cuda.empty_cache()


# ------------------------------------------------------------- eval

class Retriever:
    """BM25 over rendered episodes, filled greedily up to a token budget."""

    def __init__(self, index_eps, tok):
        import re
        from rank_bm25 import BM25Okapi
        self._re = re
        self.docs = [B.render_episode(e) for e in index_eps]
        self.lens = [len(tok(x, add_special_tokens=False)["input_ids"]) for x in self.docs]
        self.bm = BM25Okapi([self.toks(x) for x in self.docs])

    def toks(self, s):
        return self._re.findall(r"[a-z0-9\-\.\*']+", s.lower())

    def context(self, query: str, budget_tokens: int) -> str:
        scores = self.bm.get_scores(self.toks(query))
        order = sorted(range(len(self.docs)), key=lambda i: -scores[i])
        chosen, used = [], 0
        for i in order:
            if used + self.lens[i] > budget_tokens:
                break
            chosen.append(self.docs[i]); used += self.lens[i]
        return "\n\n".join(chosen)


def with_memory(question: str, rules: str | None, knn: str | None) -> str:
    parts = []
    if rules:
        parts.append("Your notes about csp-toolkit:\n<notes>\n" + rules + "\n</notes>")
    if knn:
        parts.append("Relevant logs of past csp-toolkit runs:\n<logs>\n" + knn + "\n</logs>")
    return "\n\n".join(parts + [question])


def stage_eval(out: Path):
    d = jload(out / "data.json")
    ev = jload(out / "eval.json")
    tok = tokenizer()
    eng = llm(max_len=max(BUDGETS) + 8192, lora=True)
    sq = [B.struct_prompt(e["policy"]) for e in ev["struct"]]
    fq = [B.fact_prompt(f["host"]) for f in ev["fact"]]
    results = jload(out / "results.json") if (out / "results.json").exists() else {}

    def run(key, struct_prompts, fact_prompts, lora=None):
        if key in results:
            return
        outs = generate(eng, [chat(tok, p) for p in struct_prompts + fact_prompts], max_tokens=300, lora_path=lora)
        s_out, f_out = outs[:len(struct_prompts)], outs[len(struct_prompts):]
        results[key] = {
            "struct": [B.score_struct(o, g) for o, g in zip(s_out, ev["struct"])],
            "fact": [dict(B.score_fact(o, f["listed"]), host=f["host"], listed=f["listed"]) for o, f in zip(f_out, ev["fact"])],
            "samples": {"struct": s_out[:3], "fact": f_out[:3]}}
        jdump(results, out / "results.json")
        print(key, B.summarize_struct(results[key]["struct"]),
              "fact acc %.3f" % (sum(r["ok"] for r in results[key]["fact"]) / len(results[key]["fact"])))

    run("base", sq, fq)
    for n in NS:
        R = Retriever(d["episodes"][:n], tok)
        rules_path = out / "notes" / f"rules_{n}.txt"
        rules = rules_path.read_text() if rules_path.exists() else None
        for b in BUDGETS:
            run(f"knn@{b}|{n}",
                [with_memory(q, None, R.context(e["policy"], b)) for q, e in zip(sq, ev["struct"])],
                [with_memory(q, None, R.context(f["host"], b)) for q, f in zip(fq, ev["fact"])])
        if rules:
            run(f"rules|{n}", [with_memory(q, rules, None) for q in sq], [with_memory(q, rules, None) for q in fq])
            b = BUDGETS[0]
            run(f"rules+knn@{b}|{n}",
                [with_memory(q, rules, R.context(e["policy"], b)) for q, e in zip(sq, ev["struct"])],
                [with_memory(q, rules, R.context(f["host"], b)) for q, f in zip(fq, ev["fact"])])
        for arm in ("replay", "replaymatched", "dream"):
            lp = out / "lora" / f"{arm}_{n}"
            if (lp / "adapter_config.json").exists():
                run(f"{arm}|{n}", sq, fq, lora=str(lp))
                if arm == "dream" and rules:
                    run(f"dream+rules|{n}", [with_memory(q, rules, None) for q in sq],
                        [with_memory(q, rules, None) for q in fq], lora=str(lp))


# ------------------------------------------------------------- report

def stage_report(out: Path):
    d = jload(out / "data.json")
    ev = jload(out / "eval.json")
    res = jload(out / "results.json")
    rows = []
    for key, r in res.items():
        arm, _, n = key.partition("|")
        s = B.summarize_struct(r["struct"])
        n_eps = int(n) if n else 0
        ex = B.exposure(d["episodes"][:n_eps]) if n_eps else {}
        def acc(sel):
            sel = list(sel)
            return round(sum(x["ok"] for x in sel) / len(sel), 3) if sel else None
        f = r["fact"]
        rows.append({"arm": arm, "N": n_eps, "struct_f1": round(s["micro_f1"], 3),
                     "per_check": round(s["per_check_acc"], 3), "grade": round(s["grade_acc"], 3),
                     "sev": round(s["sev_acc"], 3), "parse": round(s["parse_rate"], 3),
                     "fact_all": acc(f),
                     "fact_neg": acc(x for x in f if not x["listed"]),
                     "fact_pos_seen0": acc(x for x in f if x["listed"] and ex.get(x["host"], 0) == 0),
                     "fact_pos_seen1_4": acc(x for x in f if x["listed"] and 1 <= ex.get(x["host"], 0) <= 4),
                     "fact_pos_seen5plus": acc(x for x in f if x["listed"] and ex.get(x["host"], 0) >= 5)})
    rows.sort(key=lambda r: (r["N"], r["arm"]))
    # Paired bootstrap (same eval items) of each weights arm minus knn at the
    # smallest budget, on grade and severity accuracy: the pre-registered test.
    rng = random.Random(0)
    kb = f"knn@{BUDGETS[0]}"
    tests = []
    for key, r in res.items():
        arm, _, n = key.partition("|")
        if arm not in ("replay", "replaymatched", "dream") or f"{kb}|{n}" not in res:
            continue
        k = res[f"{kb}|{n}"]["struct"]
        for metric in ("grade_ok", "sev_ok"):
            d = [float(a[metric]) - float(b[metric]) for a, b in zip(r["struct"], k)]
            boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
            tests.append({"arm": arm, "N": int(n), "metric": metric, "diff": round(sum(d) / len(d), 3),
                          "ci95": [round(boots[50], 3), round(boots[1949], 3)]})
    jdump(tests, out / "tests.json")
    for t in sorted(tests, key=lambda t: (t["N"], t["arm"], t["metric"])):
        print("TEST", t)
    jdump(rows, out / "report.json")
    cols = list(rows[0])
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "notes", "dreams", "train", "eval", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"data": lambda: stage_data(out), "notes": lambda: stage_notes(out),
     "dreams": lambda: stage_dreams(out), "train": lambda: stage_train(out, a.arm),
     "eval": lambda: stage_eval(out), "report": lambda: stage_report(out)}[a.stage]()
