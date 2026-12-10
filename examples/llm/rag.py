#!/usr/bin/env python3
"""rag.py - answer questions with up-to-date information from Wikipedia using fp8llm (minimal RAG).

For each question:
  1. the model turns the question into a short web search query (skip with --no-rewrite)
  2. Wikipedia is searched through its official API (no API key), and the top pages are read
  3. the page text is cut into passages, the ones that best match the question are kept
     (within --budget characters, since prefill on a CPU is the slow part)
  4. fp8llm answers from those passages, with the source URLs listed

Standard library only.  Usage:
  python3 rag.py ~/fp8llm-models/qwen3-8b.fp8l                 # interactive
  python3 rag.py ~/fp8llm-models/qwen3-8b.fp8l -q "2026年のGDPランキングは?"
"""
import argparse, html, json, math, unicodedata, html.parser, os, re, subprocess, sys, time, urllib.parse, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = "fp8llm-rag/0.1 (fp8simd example script)"


def wiki_api(lang, **params):
    params.update(format="json", formatversion="2")
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def search(query, n, lang):
    """Wikipedia full-text search (official API, no key): list of (title, url, snippet)."""
    d = wiki_api(lang, action="query", list="search", srsearch=query, srlimit=n)
    strip = lambda s: html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
    return [(h["title"], f"https://{lang}.wikipedia.org/wiki/" + urllib.parse.quote(h["title"].replace(" ", "_")),
             strip(h.get("snippet", ""))) for h in d.get("query", {}).get("search", [])]


def page_html(title, lang):
    d = wiki_api(lang, action="parse", page=title, prop="text", redirects=1)
    return d.get("parse", {}).get("text", "")


class TextExtractor(html.parser.HTMLParser):
    """Wikipedia article HTML -> text.  A table row becomes one line "a | b | c", and the
    table's header row is emitted as a "\x01header" line so passages can repeat it."""
    SKIP = {"script", "style", "noscript", "sup", "figure", "math"}
    SKIP_CLASS = ("navbox", "reflist", "references", "mw-editsection", "toc", "infobox", "hatnote",
                  "metadata", "sidebar", "thumb", "mw-references-wrap", "noprint")
    BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "table", "caption", "dd", "dt"}

    def __init__(self):
        super().__init__()
        self.parts, self.stack, self.skip, self.rows, self.row = [], [], 0, [], None

    def handle_starttag(self, tag, attrs):
        cls = dict(attrs).get("class") or ""
        skip = tag in self.SKIP or any(c in cls for c in self.SKIP_CLASS)
        if tag not in ("br", "img", "meta", "link", "hr", "wbr", "input"):
            self.stack.append((tag, skip))
            self.skip += skip
        if self.skip:
            return
        if tag == "table":
            self.rows.append(0)
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.row.append("")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if not any(t == tag for t, _ in self.stack):
            return
        while self.stack:
            t, sk = self.stack.pop()
            self.skip -= sk
            if t == tag:
                break
        if self.skip:
            return
        if tag == "tr" and self.row is not None:
            cells = [re.sub(r"\s+", " ", c).strip() for c in self.row]
            line = " | ".join(c for c in cells if c)
            if line and self.rows:
                self.parts.append(("\n\x01" if self.rows[-1] == 0 else "\n") + line + "\n")
                self.rows[-1] += 1
            self.row = None
        elif tag == "table":
            if self.rows:
                self.rows.pop()
            self.parts.append("\n\x02\n")
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, d):
        if self.skip:
            return
        if self.row is not None and self.row:
            self.row[-1] += d
        elif self.row is None:
            self.parts.append(d)


def page_text(title, lang):
    p = TextExtractor()
    try:
        p.feed(page_html(title, lang))
    except Exception:
        return ""
    lines = [re.sub(r"[ \t　]+", " ", l).strip() for l in "".join(p.parts).split("\n")]
    return "\n".join(l for l in lines if len(l) > 1 or l in ("\x02",))


STOP = set("the a an of in on for to and or by is are was were what who which how when where top list".split())


def terms(s):
    """lowercase words / numbers, plus character bigrams for CJK text"""
    s = s.lower()
    t = [w for w in re.findall(r"[a-z0-9][a-z0-9.\-]*", s) if w not in STOP]
    for run in re.findall(r"[぀-ヿ一-鿿]+", s):
        t += [run[i:i + 2] for i in range(max(1, len(run) - 1))]
    return t


def passages(text, size=400, first_table=800):
    """chunks of about `size` characters cut at line ends, as (text, kind): kind 0 = prose,
    1 = start of a table (header + top rows, up to `first_table` characters), 2 = rest of a table.
    Table chunks start with the table header."""
    out, cur, header, last, kind = [], "", None, "", 0

    def flush():
        if cur.strip() and cur.strip() != last:
            out.append((cur.strip(), kind))

    for line in text.split("\n"):
        if line.startswith("\x01"):   # table header row; the line before it usually says what the table is
            flush()
            header = (last + "\n" if last and len(last) < 200 else "") + line[1:]
            cur, kind = header + "\n", 1
            continue
        if line == "\x02":
            flush()
            header, cur, kind = None, "", 0
            continue
        if header is None:
            last = line
        if len(cur) + len(line) > (first_table if kind == 1 else size) and cur:
            flush()
            if header:
                cur, kind = header + "\n", 2
            else:
                cur = ""
        cur += line + "\n"
    flush()
    return out


def build_context(question, query, results, pages, budget):
    question = unicodedata.normalize("NFKC", question)
    q = set(terms(question)) | set(terms(query))
    cands, kinds = [], []   # (result index, position in page, text), passage kind
    for i, (title, url, snip) in enumerate(results):
        for j, (p, k) in enumerate(passages(pages.get(url, ""))):
            cands.append((i, j, p))
            kinds.append(k)
    if not cands:   # no page text: fall back to the search snippets
        cands = [(i, 0, r[2]) for i, r in enumerate(results) if r[2]]
        kinds = [0] * len(cands)
    # BM25 over the passages
    toks = [terms(p) + terms(results[i][0]) for i, _, p in cands]   # page title counts for every passage
    N, avg = len(cands), sum(map(len, toks)) / max(1, len(cands))
    df = {w: sum(1 for t in toks if w in t) for w in q}
    scored = []
    for (i, j, p), t, k in zip(cands, toks, kinds):
        sc = 0.0
        for w in q:
            f = t.count(w)
            if f:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(t) / avg))
        sc *= 1.0 / (1 + 0.15 * i)                  # earlier search hits are more relevant
        sc *= 1.0 + 0.3 * (j < 3)                    # so is the lead of an article
        # the top of a table (header + first rows) is what ranking / "largest" questions need;
        # rows from the middle of a long table match keywords just as well but are rarely the answer
        sc *= {0: 1.0, 1: 2.0, 2: 0.3}[k]
        sc *= 1.0 + 0.2 * min(1, len(re.findall(r"\d[\d,.]*", p)) / 10)   # figures help for facts
        scored.append((sc, i, j, p))
    scored.sort(key=lambda c: -c[0])
    picked, total = [], 0
    for sc, i, j, p in scored:
        if sc <= 0 or total + len(p) > budget:
            continue
        picked.append((i, j, p))
        total += len(p)
    picked.sort()
    blocks = [f"[{i + 1}] {results[i][0]}\n{p}" for i, j, p in picked]
    return "\n\n".join(blocks), sorted({i for i, _, _ in picked})


def run_llm(args, prompt, system, n, temp, stream):
    cmd = [os.path.join(HERE, "fp8llm"), args.model, "-c", "-i", prompt, "-n", str(n), "-t", str(temp)]
    if system:
        cmd += ["-y", system]
    if args.threads:
        cmd += ["-T", str(args.threads)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out = b""
    while True:
        b = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(1)
        if not b:
            break
        out += b
        if stream:
            sys.stdout.buffer.write(b)
            sys.stdout.flush()
    err = p.stderr.read().decode(errors="replace")
    p.wait()
    stats = re.search(r"prefill: (\d+) tok in ([\d.]+) s.*decode: (\d+) tok in ([\d.]+) s", err)
    return out.decode(errors="replace").strip(), stats


def answer(args, question):
    t0 = time.time()
    today = time.strftime("%Y-%m-%d")
    query = question
    if not args.no_rewrite:
        lang = {"en": "English", "ja": "Japanese"}.get(args.lang, args.lang)
        query, _ = run_llm(args, "You write search queries for an encyclopedia. Do not answer the question. "
                                 f"Give the title-like {lang} topic (2 to 4 words) of the Wikipedia article that would "
                                 "contain the answer. Output only that.\n\n"
                                 "Q: 日本の総理大臣は誰？\nA: Prime Minister of Japan\n"
                                 "Q: 世界で一番高いビルの高さは？\nA: List of tallest buildings\n"
                                 "Q: 最新のiPhoneはいつ出た？\nA: List of iPhone models\n"
                                 f"Q: {question}\nA:", None, 16, 0, False)
        query = query.splitlines()[0].strip().strip('"') if query else question
    t1 = time.time()
    try:
        results = search(query, args.results, args.lang)
    except Exception as e:
        print(f"[rag] search failed: {e}", file=sys.stderr)
        results = []
    pages = {}
    for title, url, snip in results[:args.fetch]:
        pages[url] = page_text(title, args.lang)
    t2 = time.time()
    ctx, used = build_context(question, query, results, pages, args.budget)
    print(f"[rag] query: {query} | {len(results)} Wikipedia hits, {sum(1 for v in pages.values() if v)} pages read, "
          f"{len(ctx)} chars of context | rewrite {t1 - t0:.1f}s, search+fetch {t2 - t1:.1f}s", file=sys.stderr)
    if args.show_context:
        print(ctx, file=sys.stderr)
    system = (f"Today is {today}. Answer the user's question using the search results below. "
              "Prefer the most recent figures, cite sources as [n], and say so if the results do not contain the answer. "
              "Answer in the same language as the question, concisely.")
    if not ctx:
        system = f"Today is {today}. No search results were found; say that your answer may be outdated."
    prompt = f"Search results:\n\n{ctx}\n\nQuestion: {question}" if ctx else question
    out, st = run_llm(args, prompt, system, args.n, args.temp, True)
    print()
    for i in used:
        print(f"  [{i + 1}] {results[i][1]}")
    t3 = time.time()
    if st:
        print(f"[rag] answer: prefill {st.group(1)} tok in {float(st.group(2)):.1f}s, decode {st.group(3)} tok in "
              f"{float(st.group(4)):.1f}s | total {t3 - t0:.1f}s", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="model .fp8l (tokenizer .tok next to it)")
    ap.add_argument("-q", "--question", help="ask one question and exit (default: interactive)")
    ap.add_argument("--lang", default="en", help="Wikipedia language (default en; ja works too)")
    ap.add_argument("--results", type=int, default=5, help="search hits to use (default 5)")
    ap.add_argument("--fetch", type=int, default=2, help="top pages to read in full (default 2)")
    ap.add_argument("--budget", type=int, default=1800, help="characters of context (default 1800)")
    ap.add_argument("-n", type=int, default=400, help="max answer tokens (default 400)")
    ap.add_argument("-t", "--temp", type=float, default=0, help="temperature (default 0 = greedy)")
    ap.add_argument("-T", "--threads", type=int, default=0, help="fp8llm threads (default: fp8llm's)")
    ap.add_argument("--no-rewrite", action="store_true", help="search with the question as is")
    ap.add_argument("--show-context", action="store_true", help="print the passages given to the model")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(HERE, "fp8llm")):
        sys.exit("build fp8llm first (make)")
    if args.question:
        answer(args, args.question)
        return
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q in ("/quit", "/exit"):
            break
        if q:
            try:
                answer(args, q)
            except KeyboardInterrupt:
                print("\n[rag] stopped", file=sys.stderr)


if __name__ == "__main__":
    main()
