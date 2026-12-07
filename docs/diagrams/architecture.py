"""Draws docs/diagrams/architecture.svg. Run: python3 docs/diagrams/architecture.py
Export PNG by opening the SVG in a browser (or headless Chrome --screenshot)."""
import sys
from html import escape as E
out = sys.argv[1] if len(sys.argv) > 1 else "docs/diagrams/architecture.svg"
W, H = 1640, 1060
G, B, P, O, X = "#1f6f43", "#1f4e8c", "#6b3fa0", "#c8691c", "#4a4a4a"
TINT = {G: "#eaf4ee", B: "#e8eef8", P: "#f1eaf8", O: "#fbf0e6", X: "#efefef"}
s = []
late = []
a = s.append
L = late.append
a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">')
a('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>')
a('<style>.h{paint-order:stroke;stroke-linejoin:round}</style>')
a(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
a('<text x="40" y="42" font-size="26" font-weight="700" fill="#1b1b1b">GapQuest — system architecture</text>')
a('<text x="560" y="42" font-size="15" fill="#555">Recommends the observation that would teach science the most · iOS · Android · Web</text>')

def band(x, y, w, h, label, c):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT[c]}" stroke="{c}" stroke-opacity="0.45"/>')
    L(f'<text class="h" stroke="{TINT[c]}" stroke-width="7" x="{x+14}" y="{y+22}" font-size="15" font-weight="700" fill="{c}">{E(label)}</text>')

def box(x, y, w, h, title, sub="", c=B, sub2=""):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{c}"/>')
    cx = x + w / 2
    lines = [l for l in (sub, sub2) if l]
    ty = y + h / 2 + 5 - 8 * len(lines)
    a(f'<text x="{cx}" y="{ty}" font-size="14.5" font-weight="700" fill="#fff" text-anchor="middle">{E(title)}</text>')
    for i, l in enumerate(lines):
        a(f'<text x="{cx}" y="{ty+17+i*15}" font-size="12" fill="#fff" fill-opacity="0.92" text-anchor="middle">{E(l)}</text>')

def line(pts, label=None, lx=None, ly=None, dash=False, both=False, anchor="start"):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
    extra = ' stroke-dasharray="6 4"' if dash else ""
    ms = ' marker-start="url(#ah)"' if both else ""
    a(f'<path d="{d}" fill="none" stroke="#333" stroke-width="1.6"{extra}{ms} marker-end="url(#ah)"/>')
    if label:
        L(f'<text class="h" stroke="#fff" stroke-width="5" x="{lx}" y="{ly}" font-size="12" fill="#333" font-style="italic" text-anchor="{anchor}">{E(label)}</text>')

# 1 Apps
band(40, 62, 1210, 118, "1 · App — Expo + React Native + TypeScript (one codebase → App Store, Play Store, Web)", G)
for i, (t, sub) in enumerate([("Gap map + quest list", "MapLibre"), ("Quest details", "species, season, why"),
                               ("Camera + submit", "or 'searched, not found'"), ("Impact profile", "points, gaps closed, papers")]):
    box(70 + i * 290, 100, 260, 62, t, sub, G)
# 2 API
band(40, 205, 1210, 110, "2 · API — FastAPI (Python) on Fly.io", B)
box(60, 238, 1170, 60, "/v1/quests · /v1/quests/{id} · /v1/sightings · /v1/impact",
    "Redis cache for ranked lists  ·  ML 6 species-ID check on every photo (BioCLIP)  ·  sends verified sightings to iNaturalist", B)
for x in (200, 490, 780, 1070):
    line([(x, 164), (x, 236)], both=True)
a('<text x="1085" y="200" font-size="12" fill="#333" font-style="italic">HTTPS + JSON</text>')
# 3 Recommender
band(40, 340, 1210, 175, "3 · Recommendation engine (ML/AI) — maximises expected new knowledge, not clicks", P)
steps = [("1 · Candidates", "quests within radius", "PostGIS"), ("2 · Predict", "ML 2 P(detect)", "ML 3 P(complete)"),
         ("3 · Score", "P(complete) ×", "information gain"), ("4 · Coordinate", "discount quests", "others already hold"),
         ("5 · Diversify", "mix cells + taxa", "ML 5 bandit slot"), ("6 · Explain", "why: value · near", "taste · rare")]
for i, (t, s1, s2) in enumerate(steps):
    x = 50 + i * 192
    box(x, 375, 170, 78, t, s1, P, s2)
    if i:
        line([(x - 22, 414), (x - 2, 414)])
L('<text class="h" stroke="#f1eaf8" stroke-width="6" x="60" y="490" font-size="13" fill="#3b2159">value(person, quest) = P(complete) × expected information gain( gap probability, P(detect) ) × coordination discount</text>')
L('<text class="h" stroke="#f1eaf8" stroke-width="6" x="60" y="507" font-size="12" fill="#3b2159">Counts both outcomes: a find confirms a gap; a search that finds nothing is an absence record. Code: ml/src/gapquest_ml/voi.py</text>')
line([(150, 300), (150, 373)], "request", 156, 340)
line([(1100, 373), (1100, 300)], "ranked quests", 1106, 340)
# 4 Data
band(40, 540, 1210, 125, "4 · Data — Supabase (Postgres)", B)
data = [("Postgres + PostGIS", "quests, cells, users"), ("Feature tables", "person + quest features"),
        ("Events log", "shown, opened, found,", "not found, skipped"), ("pgvector", "taste embeddings (ML 7)"),
        ("Storage", "photos, dated snapshots")]
for i, d in enumerate(data):
    box(60 + i * 237, 575, 212, 72, d[0], d[1], B, d[2] if len(d) > 2 else "")
line([(612, 300), (612, 573)], dash=True)
a('<text x="618" y="530" font-size="12" fill="#333" font-style="italic"></text>')
line([(534, 611), (511, 611)])
line([(150, 573), (150, 455)])
line([(380, 573), (380, 455)])
line([(877, 573), (877, 455)])
L('<text class="h" stroke="#e8eef8" stroke-width="5" x="618" y="568" font-size="11.5" fill="#333" font-style="italic">app events</text>')
# 5 Pipeline
band(40, 690, 1210, 115, "5 · Nightly pipeline — Python + Polars, scheduled by GitHub Actions", B)
pipe = [("Citation tracker", "papers citing our data", B), ("Build quests", "top gaps per cell", B),
        ("ML 1 · Gap model", "P(present, unrecorded)", P), ("Snap to 1 km grid", "survey effort per cell", B),
        ("Validate", "Pandera checks", O), ("Ingest", "new records since last run", B)]
for i, (t, sub, c) in enumerate(pipe):
    x = 60 + i * 200
    box(x, 727, 180, 62, t, sub, c)
    if 1 <= i:
        line([(x - 2, 758), (x - 18, 758)])
line([(150, 725), (150, 649)])
line([(330, 725), (240, 649)], "quests", 292, 681, anchor="start")
line([(1150, 725), (1150, 649)], "snapshot", 1156, 690, dash=True)
# 6 Sources
band(40, 830, 1210, 110, "6 · Open data sources (free)", X)
src = [("GBIF Literature API", "who cites the data"), ("Land cover + elevation", "NLCD, USGS"),
       ("eBird API", "bird checklists"), ("iNaturalist API", "community photos"), ("GBIF occurrences", "billions of records")]
for i, (t, sub) in enumerate(src):
    box(60 + i * 237, 864, 212, 60, t, sub, X)
line([(150, 862), (150, 791)])
line([(485, 862), (485, 791)])
line([(700, 862), (1080, 791)])
line([(1150, 862), (1150, 791)])
line([(771, 894), (746, 894)])  # placeholder removed below
s.pop()
line([(1008, 894), (985, 894)], both=False)
s.pop()
line([(985, 894), (1006, 894)])
a('<text x="938" y="950" font-size="12" fill="#333" font-style="italic">research grade → GBIF</text>')
# feedback lane: API -> iNaturalist
line([(60, 268), (24, 268), (24, 1000), (877, 1000), (877, 926)], "verified sightings go to the person's own iNaturalist account, then to GBIF — the loop closes", 40, 1020)
# 7 MLOps column
band(1290, 62, 330, 878, "7 · MLOps", O)
ops = [("Weekly training", "LightGBM · fixed seeds"), ("Offline evaluation", "must beat the champion"),
       ("MLflow", "tracking + model registry"), ("Online test", "10% interleaving"),
       ("Monitoring", "Evidently · Sentry · PostHog"), ("Data versioning", "dated Parquet + run IDs"),
       ("CI/CD", "GitHub Actions: tests, lint"), ("EAS Build + Submit", "App Store · Play Store")]
ys = [100, 185, 270, 355, 440, 560, 645, 730]
for (t, sub), y in zip(ops, ys):
    box(1315, y, 270, 62, t, sub, O)
for y1, y2 in zip(ys[:4], ys[1:5]):
    line([(1450, y1 + 64), (1450, y2 - 2)])
line([(1587, 471), (1598, 471), (1598, 131), (1589, 131)])
a('<text x="1611" y="300" font-size="12" fill="#333" font-style="italic" transform="rotate(90 1611 300)" text-anchor="middle">drift or decay → retrain</text>')
line([(1222, 611), (1278, 611), (1278, 131), (1313, 131)])
a('<text x="1192" y="676" font-size="11.5" fill="#333" font-style="italic"></text>')
line([(1313, 301), (1262, 301), (1262, 414), (1182, 414)])
L('<text class="h" stroke="#fff" stroke-width="5" x="1222" y="407" font-size="11.5" fill="#333" font-style="italic" text-anchor="middle">champion</text>')
a('<text x="1272" y="570" font-size="11.5" fill="#333" font-style="italic" text-anchor="end">features</text>')
# legend
lg = [(G, "App"), (B, "Data + API"), (P, "ML / AI"), (O, "MLOps"), (X, "External")]
a('<text x="1315" y="830" font-size="14" font-weight="700" fill="#333">Key</text>')
for i, (c, t) in enumerate(lg):
    yy = 845 + i * 18
    a(f'<rect x="1315" y="{yy}" width="14" height="12" rx="2" fill="{c}"/><text x="1336" y="{yy+11}" font-size="12.5" fill="#333">{t}</text>')
a('<text x="1450" y="857" font-size="12" fill="#333">— data flow</text>')
a('<path d="M1450,875 L1490,875" stroke="#333" stroke-width="1.6" stroke-dasharray="6 4"/><text x="1496" y="879" font-size="12" fill="#333">async</text>')
s.extend(late)
a('</svg>')
open(out, "w").write("\n".join(s))
