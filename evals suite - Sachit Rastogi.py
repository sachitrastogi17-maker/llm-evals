"""
LLM Evals Suite - Sachit Rastogi
Fixed test sets and code-based graders for four systems:
  Apna GPT            validation loss vs a bigram baseline, real-word rate, play-format rate
  Pandas Docs RAG     retrieval hit@5 and MRR on 40 questions; citation accuracy (with an LLM)
  Data Analyst Agent  accuracy on 50 SQL questions, agent vs single shot (with an LLM)
  Gapminder MCP       27 contract tests through an MCP client, checked against pandas

Usage
  python suite.py                 # CPU parts
  python suite.py --llm hf        # all parts (GPU)
"""
import argparse, asyncio, csv, importlib.util, json, math, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent       # folder that holds all five projects
P = {1: ROOT / "apna gpt" / "apna gpt - Sachit Rastogi.py",
     2: ROOT / "pandas docs rag" / "pandas docs rag - Sachit Rastogi.py",
     3: ROOT / "data analyst agent" / "data analyst agent - Sachit Rastogi.py",
     4: ROOT / "gapminder mcp server" / "gapminder mcp server - Sachit Rastogi.py",
     5: ROOT / "llm evals" / "evals - Sachit Rastogi.py"}

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def row(project, metric, value, n="", note=""):
    print(f"  {project:<14} {metric:<46} {value}")
    return {"project": project, "metric": metric, "value": value, "n": n, "note": note}

# ---------------------------------------------------------------- P1 Apna GPT
def eval_p1(samples=5, chars=600):
    import torch, random
    g = load(P[1], "apnagpt")
    res_dir = P[1].parent / "apna gpt results - Sachit Rastogi"
    import tempfile
    data_path = Path(tempfile.gettempdir()) / "tinyshakespeare.txt"   # downloaded once, not kept
    text = g.load_text(str(data_path))
    tok = g.CharTokenizer(text)
    saved = torch.load(res_dir / "apna gpt model - Sachit Rastogi.pt", map_location="cpu")
    model = g.GPT(len(saved["chars"]), **saved["arch"]); model.load_state_dict(saved["weights"]); model.eval()
    metrics = json.loads((res_dir / "metrics - Sachit Rastogi.json").read_text())
    legacy = {"bigram_val_loss": "bigram validation loss", "gpt_val_loss": "gpt validation loss",
              "loss_reduction_vs_bigram_%": "loss reduction vs bigram %"}
    metrics = {legacy.get(k, k): v for k, v in metrics.items()}

    vocab = set(re.findall(r"[a-z]+", text.lower()))
    speaker = re.compile(r"^[A-Z][A-Za-z' ]{1,30}:$")
    # baseline: sample from character bigram counts of the training text
    from collections import Counter, defaultdict
    nxt = defaultdict(Counter)
    for a, b in zip(text, text[1:]): nxt[a][b] += 1
    def bigram_sample(n, seed):
        rnd = random.Random(seed); c = "\n"; out = []
        for _ in range(n):
            ks, vs = zip(*nxt[c].items()); c = rnd.choices(ks, vs)[0]; out.append(c)
        return "".join(out)
    def score(txt):
        words = re.findall(r"[A-Za-z]+", txt)
        real = sum(w.lower() in vocab for w in words) / max(1, len(words))
        lines = [l.strip() for l in txt.split("\n") if l.strip().endswith(":")]
        fmt = sum(bool(speaker.match(l)) for l in lines) / max(1, len(lines))
        return real, fmt
    gpt_scores, base_scores = [], []
    for s in range(samples):
        torch.manual_seed(s)
        out = g.generate(model, torch.tensor([tok.encode("\n")]), chars, saved["arch"]["block"], top_k=40)
        gpt_scores.append(score(tok.decode(out[0].tolist())))
        base_scores.append(score(bigram_sample(chars, s)))
    avg = lambda xs, i: round(100 * sum(x[i] for x in xs) / len(xs), 1)
    return [
        row("Apna GPT", "validation loss (bigram baseline)", metrics["bigram validation loss"]),
        row("Apna GPT", "validation loss (Apna GPT)", metrics["gpt validation loss"]),
        row("Apna GPT", "loss reduction vs baseline %", metrics["loss reduction vs bigram %"]),
        row("Apna GPT", "real-word rate % (baseline)", avg(base_scores, 0), f"{samples} samples x {chars} chars"),
        row("Apna GPT", "real-word rate % (Apna GPT)", avg(gpt_scores, 0), f"{samples} samples x {chars} chars"),
        row("Apna GPT", "speaker lines in play format % (baseline)", avg(base_scores, 1)),
        row("Apna GPT", "speaker lines in play format % (Apna GPT)", avg(gpt_scores, 1)),
    ]

# ---------------------------------------------------------------- P2 RAG
def eval_p2(llm=None, model=None):
    r = load(P[2], "rag")
    chunks, _ = r.build_corpus()
    qs = r.load_questions(P[2].parent / "test questions - Sachit Rastogi.csv")
    bm25, tfidf = r.BM25Retriever(chunks), r.TfidfRetriever(chunks)
    rets = [bm25, tfidf, r.HybridRetriever([bm25, tfidf])]
    if llm:
        dense = r.DenseRetriever(chunks)
        best = r.HybridRetriever([bm25, tfidf, dense])
        rets += [dense, best, r.RewriteRetriever(best, llm, model)]
    out = []
    for ret in rets:
        s, _ = r.eval_retrieval(ret, qs)
        out.append(row("Pandas Docs RAG", f"hit@5 % ({ret.name})", s["hit@5 %"], len(qs)))
        out.append(row("Pandas Docs RAG", f"MRR ({ret.name})", s["MRR"], len(qs)))
    if llm:
        cited = used = 0
        for q in qs:
            ans = r.answer(q["question"], rets[-1], llm, model)["answer"] or ""
            refs = [c.replace("pandas.", "") for c in re.findall(r"\[([\w.]+)\]", ans)]
            cited += any(c in q["gold"] for c in refs)
            # the answer uses a correct pandas function, e.g. .rolling( or pd.qcut(
            names = {g.split(".")[-1] for g in q["gold"]}
            used += any(re.search(rf"\b{re.escape(n)}\s*\(", ans) or f"`{n}`" in ans for n in names)
        out.append(row("Pandas Docs RAG", "answers that use a correct pandas function %", round(100 * used / len(qs), 1), len(qs)))
        out.append(row("Pandas Docs RAG", "answers that cite a correct page in [brackets] %", round(100 * cited / len(qs), 1), len(qs)))
    else:
        out.append(row("Pandas Docs RAG", "semantic search, query rewrite, citation accuracy", "needs --llm", "", "needs Hugging Face models"))
    return out

# ---------------------------------------------------------------- P3 Agent
def eval_p3(llm=None, model="Qwen/Qwen2.5-Coder-1.5B-Instruct"):
    if llm != "hf":
        return [row("Data Analyst Agent", "accuracy on 50 SQL questions, agent vs single shot", "needs --llm hf", "", "needs an LLM")]
    ev, ag = load(P[5], "evalsharness"), load(P[3], "agent")
    con = ev.build_db(); qs = ev.load_evalset(P[5].parent / "eval set - Sachit Rastogi.csv")
    hf = ev.HFModel(model)
    single = ev.evaluate(con, qs, hf, model, "basic")
    chat = ag.HFChat.__new__(ag.HFChat)                                    # reuse the loaded model
    chat.torch, chat.m, chat.tok = hf.torch, hf.model, hf.tok
    tools, passed, rescued = ag.Tools(con), 0, 0
    for q in qs:
        res = ag.run_agent(q["question"], chat, tools, verbose=False)
        ok = ev.grade(con, q["gold sql"], res["final sql"])[0]
        passed += ok
        rescued += ok and any(t["type"] in ("tool", "final-rejected") and t.get("observation", "").startswith("ERROR") for t in res["trace"])
    s = sum(x["passed"] for x in single)
    return [row("Data Analyst Agent", "accuracy, single shot (of 50)", s, 50),
            row("Data Analyst Agent", "accuracy, agent (of 50)", passed, 50),
            row("Data Analyst Agent", "answers rescued by fixing its own SQL error", rescued, 50)]

# ---------------------------------------------------------------- P4 MCP server
def eval_p4():
    import plotly.express as px
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    df = px.data.gapminder()
    if not hasattr(df, "nlargest"): df = df.to_pandas()
    col = {"life_exp": "lifeExp", "population": "pop", "gdp_per_capita": "gdpPercap"}
    num = lambda s: float(s.replace("$", "").replace(",", ""))
    cases = []   # (description, tool, args, check(text) -> bool)

    for metric, year, cont, lowest, n in [("life_exp", 2007, None, False, 5), ("gdp_per_capita", 1952, "Europe", False, 3),
                                         ("population", 1977, "Asia", True, 4), ("life_exp", 1982, "Africa", True, 5),
                                         ("gdp_per_capita", 2007, "Americas", False, 5), ("population", 2007, "Oceania", False, 2)]:
        d = df[df.year == year]
        if cont: d = d[d.continent == cont]
        exp = (d.nsmallest if lowest else d.nlargest)(n, col[metric]).country.tolist()
        cases.append((f"top_countries {metric} {year} {cont or 'world'} {'lowest' if lowest else 'highest'} {n}",
                      "top-countries", dict(metric=metric, year=year, continent=cont, n=n, lowest=lowest),
                      lambda t, exp=exp: re.findall(r"^\d+\. (.+?): ", t, re.M) == exp))
    for names, metric, year in [(["India", "China", "Japan"], "population", 2007),
                                (["Brazil", "Mexico", "Argentina", "Chile"], "gdp_per_capita", 1992),
                                (["Kenya", "Nigeria"], "life_exp", 1962)]:
        d = df[(df.year == year) & df.country.isin(names)].sort_values(col[metric], ascending=False)
        exp = list(zip(d.country, d[col[metric]]))
        def chk(t, exp=exp):
            got = re.findall(r"^- (.+?): (.+)$", t, re.M)
            return [c for c, _ in got] == [c for c, _ in exp] and all(
                math.isclose(num(v), e, rel_tol=1e-3, abs_tol=0.06) for (_, v), (_, e) in zip(got, exp))
        cases.append((f"compare_countries {metric} {year}", "compare-countries", dict(countries=names, metric=metric, year=year), chk))
    for c in ["India", "Germany", "Brazil", "Egypt"]:
        d = df[(df.country == c) & (df.year == 2007)].iloc[0]
        cont = df[(df.continent == d.continent) & (df.year == 2007)]
        rank = int((cont.lifeExp > d.lifeExp).sum() + 1)
        cases.append((f"country_profile {c}", "country-profile", dict(country=c),
                      lambda t, d=d, rank=rank: f"{d.lifeExp:.1f} in 2007" in t and f"rank {rank} of" in t.split("\n")[1]))
    for c, metric in [("Japan", "life_exp"), ("Ghana", "gdp_per_capita"), ("Mexico", "population")]:
        exp = df[df.country == c].sort_values("year")[col[metric]].tolist()
        cases.append((f"trend {c} {metric}", "trend", dict(country=c, metric=metric),
                      lambda t, exp=exp, metric=metric: [num(v) for v in re.findall(r"^\d{4}: (.+)$", t, re.M)] == pytest_round(exp, metric)))
    for cont in ["Africa", "Americas", "Asia", "Europe", "Oceania"]:
        n = df[df.continent == cont].country.nunique()
        cases.append((f"list_countries {cont}", "list-countries", dict(continent=cont), lambda t, n=n: t.startswith(f"{n} countries")))
    cases += [
        ("error: misspelled country suggests the right one", "country-profile", dict(country="Inda"), lambda t: "India" in t and "Did you mean" in t),
        ("error: alias 'USA' is understood", "country-profile", dict(country="USA"), lambda t: t.startswith("United States")),
        ("error: unknown metric lists valid ones", "top-countries", dict(metric="gdp"), lambda t: "gdp_per_capita" in t),
        ("error: year without data", "top-countries", dict(metric="population", year=2010), lambda t: "No data for 2010" in t),
        ("error: write SQL refused", "run-sql", dict(query="DROP TABLE countries"), lambda t: "Only a single read-only" in t),
        ("error: CTE that writes refused", "run-sql", dict(query="WITH x AS (SELECT 1) DELETE FROM countries"), lambda t: "readonly" in t or "read-only" in t),
    ]

    async def go():
        params = StdioServerParameters(command=sys.executable, args=[str(P[4])])
        results = []
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                for desc, tool, args, check in cases:
                    args = {k: v for k, v in args.items() if v is not None}
                    t = (await s.call_tool(tool, args)).content[0].text
                    try: ok = bool(check(t))
                    except Exception: ok = False
                    results.append((desc, ok, t))
        return results
    results = asyncio.run(go())
    for desc, ok, t in results:
        if not ok: print(f"    FAIL {desc}\n{t[:300]}")
    passed = sum(ok for _, ok, _ in results)
    return [row("Gapminder MCP Server", "contract tests passed", f"{passed}/{len(results)}", len(results),
                "tool outputs checked against pandas; error handling")], results

def pytest_round(vals, metric):
    """Values as the server prints them: population whole, GDP to $1, life expectancy to 0.1."""
    if metric == "population": return [float(int(v)) for v in vals]
    if metric == "gdp_per_capita": return [float(f"{v:.0f}") for v in vals]
    return [float(f"{v:.1f}") for v in vals]

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["hf", "ollama"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct", help="LLM for RAG answers and query rewriting")
    ap.add_argument("--agent-model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "suite results - Sachit Rastogi"))
    ap.add_argument("--only", nargs="+", type=int, choices=[1, 2, 3, 4])
    a = ap.parse_args()
    only = set(a.only or [1, 2, 3, 4])
    out = Path(a.out); out.mkdir(exist_ok=True)
    rows, p4_detail = [], []
    print("Running evals ...")
    if 1 in only: rows += eval_p1()
    if 2 in only: rows += eval_p2(a.llm, a.model)
    if 3 in only: rows += eval_p3(a.llm, a.agent_model)
    if 4 in only:
        r4, p4_detail = eval_p4(); rows += r4
    with open(out / "scorecard - Sachit Rastogi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if p4_detail:
        with open(out / "mcp contract tests - Sachit Rastogi.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["test", "passed", "output"])
            w.writerows([(d, int(ok), t) for d, ok, t in p4_detail])
    md = ["# LLM Evals Suite: scorecard", "", f"Run on {time.strftime('%d %b %Y')}.", "",
          "| Project | Metric | Value | Test size |", "|---|---|---|---|"]
    md += [f"| {r['project']} | {r['metric']} | {r['value']} | {r['n']} |" for r in rows]
    (out / "scorecard - Sachit Rastogi.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved to {out}/")

if __name__ == "__main__":
    main()
