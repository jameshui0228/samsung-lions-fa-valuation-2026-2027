#!/usr/bin/env python3
"""
Generates 4 crisp editorial data-analyst charts (SVG + 2.5x Retina PNG via Chrome Headless + PyMuPDF)
for the KU-SDA Magazine flagship Samsung Lions feature:
"전광판이 원태인과 구자욱을 정반대로 속이고 있다 — 88만 구 3D 스터프·기대성적(xStats)·벡터 임베딩으로 푼
 삼성 라이온즈 FA 2인의 진짜 가치와 2027 시뮬레이션"
"""
import html as html_lib
import json
import os
import pathlib
import subprocess
import fitz

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "outputs" / "data"
CHART_DIR = REPO_ROOT / "magazine" / "charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = REPO_ROOT / ".tmp_charts"
TMP_DIR.mkdir(parents=True, exist_ok=True)
FONTS_DIR = pathlib.Path(os.environ.get("PRETENDARD_FONT_DIR", "./fonts"))

data = json.loads((DATA_DIR / "samsung_fa_valuation_verified.json").read_text(encoding="utf-8"))

# Editorial Palette (KU-SDA Crisp White + Samsung Royal Blue Accent)
BG = "#FFFFFF"
INK = "#16181D"
MUTED = "#5A6270"
LIGHT = "#858E9B"
GRID = "#E6E9EF"
RULE = "#C5CCD6"
BLUE = "#074CA1"       # Samsung Lions Royal Blue
NAVY = "#142A4F"       # Deep editorial navy
BLUE_SOFT = "#B8CFE8"
CRIMSON = "#B03A2E"    # Signal / Alert crimson
CRIMSON_SOFT = "#E5B3AD"
AMBER = "#B86B11"
STONE = "#8C96A5"
STONE_LIGHT = "#D5DBE3"
SUBTLE_BG = "#F6F8FB"
FONT = "Pretendard, -apple-system, BlinkMacSystemFont, sans-serif"


def esc(s):
    return html_lib.escape(str(s))


def svg_wrap(w, h, body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" style="font-family:{FONT};background:{BG};">{body}</svg>'


def render_svg_to_png(name: str, svg_str: str, w: int, h: int):
    svg_path = CHART_DIR / f"{name}.svg"
    svg_path.write_text(svg_str, encoding="utf-8")

    html_doc = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><style>
@font-face {{ font-family: 'Pretendard'; src: url('file://{FONTS_DIR}/Pretendard-Regular.ttf') format('truetype'); font-weight: 400; }}
@font-face {{ font-family: 'Pretendard'; src: url('file://{FONTS_DIR}/Pretendard-Medium.ttf') format('truetype'); font-weight: 500; }}
@font-face {{ font-family: 'Pretendard'; src: url('file://{FONTS_DIR}/Pretendard-SemiBold.ttf') format('truetype'); font-weight: 600; }}
@font-face {{ font-family: 'Pretendard'; src: url('file://{FONTS_DIR}/Pretendard-Bold.ttf') format('truetype'); font-weight: 700; }}
@page {{ size: {w}px {h}px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; background: #FFFFFF; overflow: hidden; }}
svg {{ display: block; width: {w}px; height: {h}px; }}
</style></head><body>{svg_str}</body></html>"""

    html_path = TMP_DIR / f"{name}.html"
    pdf_path = TMP_DIR / f"{name}.pdf"
    png_path = CHART_DIR / f"{name}.png"
    html_path.write_text(html_doc, encoding="utf-8")

    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    subprocess.run([
        chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
        f"file://{html_path}"
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    doc = fitz.open(str(pdf_path))
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)
    pix.save(str(png_path))
    doc.close()
    print(f"Rendered {name}: {pix.width}x{pix.height} px")


# ==============================================================================
# FIG 1: The Mirror-Image Market Mispricing (Won Tae-in ERA vs xERA | Gu Ja-wook wOBA vs xwOBA)
# ==============================================================================
def build_fig1():
    W, H = 760, 445
    parts = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(f'<text x="24" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.06em">FIG 01 · MIRROR-IMAGE MARKET MISPRICING</text>')
    parts.append(f'<text x="24" y="53" font-size="18.2" font-weight="700" fill="{INK}">전광판은 원태인과 구자욱을 정반대로 속이고 있다 (2023–2026)</text>')
    parts.append(f'<text x="24" y="72" font-size="11.2" fill="{MUTED}">표면 성적(실선) 대 프로세스 기대성적(파란선): 원태인은 역대급 불운 저평가(좌), 구자욱은 진화+BABIP 거품(우)</text>')
    parts.append(f'<line x1="24" y1="84" x2="{W-24}" y2="84" stroke="{RULE}" stroke-width="0.8"/>')

    years = [2023, 2024, 2025, 2026]
    wt = {r["year"]: r for r in data["won_taein"]["seasons"]}
    gu = {r["year"]: r for r in data["gu_jawook"]["seasons"]}

    # --- PANEL A: Won Tae-in ERA vs xERA & FIP (Inverted? No, standard ERA axis: lower is better, clearly labeled!) ---
    lx0, ly0, lw, lh = 56, 130, 306, 202
    parts.append(f'<text x="24" y="106" font-size="12.5" font-weight="700" fill="{INK}">A. 원태인: 표면 ERA vs 기대 xERA · FIP</text>')

    emin, emax = 2.8, 5.0
    def wx(i): return lx0 + 26 + i * (lw - 52) / 3.0
    def wy(v): return ly0 + lh - (v - emin) / (emax - emin) * lh

    # Highlight 2026 luck gap band
    x26 = wx(3)
    y_era26, y_xera26 = wy(wt[2026]["ERA"]), wy(wt[2026]["xERA"])
    parts.append(f'<rect x="{x26-18:.1f}" y="{y_era26:.1f}" width="36" height="{y_xera26 - y_era26:.1f}" fill="#FDF2F1" rx="3"/>')

    for gv in [3.0, 3.5, 4.0, 4.5, 5.0]:
        gy = wy(gv)
        parts.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0+lw}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{lx0-7}" y="{gy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">{gv:.1f}</text>')
    parts.append(f'<text x="{lx0}" y="{ly0-9}" text-anchor="start" font-size="8.8" font-weight="700" fill="{MUTED}">ERA (낮을수록 우수)</text>')

    pts_era = " ".join([f"{wx(i):.1f},{wy(wt[y]['ERA']):.1f}" for i, y in enumerate(years)])
    pts_xera = " ".join([f"{wx(i):.1f},{wy(wt[y]['xERA']):.1f}" for i, y in enumerate(years)])
    pts_fip = " ".join([f"{wx(i):.1f},{wy(wt[y]['FIP']):.1f}" for i, y in enumerate(years)])
    parts.append(f'<polyline points="{pts_fip}" fill="none" stroke="{BLUE_SOFT}" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append(f'<polyline points="{pts_xera}" fill="none" stroke="{BLUE}" stroke-width="2.8"/>')
    parts.append(f'<polyline points="{pts_era}" fill="none" stroke="{CRIMSON}" stroke-width="2.8"/>')

    for i, y in enumerate(years):
        xi = wx(i)
        parts.append(f'<circle cx="{xi:.1f}" cy="{wy(wt[y]["FIP"]):.1f}" r="3.2" fill="#FFFFFF" stroke="{NAVY}" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{xi:.1f}" cy="{wy(wt[y]["xERA"]):.1f}" r="{4.8 if y==2026 else 3.6}" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<circle cx="{xi:.1f}" cy="{wy(wt[y]["ERA"]):.1f}" r="{4.8 if y==2026 else 3.6}" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<text x="{xi:.1f}" y="{ly0+lh+16}" text-anchor="middle" font-size="10" font-weight="{"700" if y==2026 else "500"}" fill="{INK if y==2026 else MUTED}">{y}</text>')

    # Crisp non-overlapping annotations on Panel A
    parts.append(f'<text x="{wx(3)+14:.1f}" y="{y_era26-10:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="{CRIMSON}">표면 ERA 4.52 (BABIP .347 #4)</text>')
    parts.append(f'<text x="{wx(3)+16:.1f}" y="{wy(wt[2026]["FIP"])+34:.1f}" text-anchor="end" font-size="9.3" font-weight="700" fill="{BLUE}" stroke="#FFFFFF" stroke-width="2.5" paint-order="stroke">xERA 3.56 · FIP 3.46 (4년 최고)</text>')
    mid_a = (y_era26 + y_xera26) / 2
    parts.append(f'<text x="{x26:.1f}" y="{mid_a-2:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{CRIMSON}">+0.96</text>')
    parts.append(f'<text x="{x26:.1f}" y="{mid_a+9:.1f}" text-anchor="middle" font-size="7.9" font-weight="600" fill="{CRIMSON}">불운 격차</text>')
    parts.append(f'<text x="{wx(0)+5:.1f}" y="{wy(wt[2023]["ERA"])+15:.1f}" font-size="8.8" font-weight="600" fill="{CRIMSON}">3.24</text>')
    parts.append(f'<text x="{wx(1):.1f}" y="{wy(wt[2024]["xERA"])+16:.1f}" text-anchor="middle" font-size="8.5" font-weight="600" fill="{BLUE}" stroke="#FFFFFF" stroke-width="2.4" paint-order="stroke">xERA 4.44</text>')

    parts.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{RULE}" stroke-width="1"/>')
    # Panel A legend
    parts.append(f'<line x1="{lx0}" y1="{ly0+lh+31}" x2="{lx0+16}" y2="{ly0+lh+31}" stroke="{CRIMSON}" stroke-width="2.6"/>')
    parts.append(f'<text x="{lx0+20}" y="{ly0+lh+34.5}" font-size="8.8" fill="{INK}">표면 ERA</text>')
    parts.append(f'<line x1="{lx0+72}" y1="{ly0+lh+31}" x2="{lx0+88}" y2="{ly0+lh+31}" stroke="{BLUE}" stroke-width="2.6"/>')
    parts.append(f'<text x="{lx0+92}" y="{ly0+lh+34.5}" font-size="8.8" fill="{INK}">기대 xERA</text>')
    parts.append(f'<line x1="{lx0+150}" y1="{ly0+lh+31}" x2="{lx0+166}" y2="{ly0+lh+31}" stroke="{BLUE_SOFT}" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{lx0+170}" y="{ly0+lh+34.5}" font-size="8.8" fill="{MUTED}">FIP</text>')

    # --- PANEL B: Gu Ja-wook wOBA vs Skill xwOBA ---
    rx0, ry0, rw, rh = 426, 130, 310, 202
    parts.append(f'<text x="394" y="106" font-size="12.5" font-weight="700" fill="{INK}">B. 구자욱: 표면 wOBA vs 기대 xwOBA</text>')

    wmin, wmax = 0.350, 0.475
    def gx(i): return rx0 + 26 + i * (rw - 52) / 3.0
    def gy_w(v): return ry0 + rh - (v - wmin) / (wmax - wmin) * rh

    gx26 = gx(3)
    y_w26, y_xw26 = gy_w(gu[2026]["woba"]), gy_w(gu[2026]["xwOBA"])
    parts.append(f'<rect x="{gx26-18:.1f}" y="{y_w26:.1f}" width="36" height="{y_xw26 - y_w26:.1f}" fill="#FDF2F1" rx="3"/>')

    for gv in [0.35, 0.38, 0.41, 0.44, 0.47]:
        yy = gy_w(gv)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{rx0-7}" y="{yy+3.5:.1f}" text-anchor="end" font-size="9.5" fill="{MUTED}">.{int(round(gv*1000)):03d}</text>')
    parts.append(f'<text x="{rx0}" y="{ry0-9}" text-anchor="start" font-size="8.8" font-weight="700" fill="{MUTED}">wOBA (높을수록 우수)</text>')

    pts_w = " ".join([f"{gx(i):.1f},{gy_w(gu[y]['woba']):.1f}" for i, y in enumerate(years)])
    pts_xw = " ".join([f"{gx(i):.1f},{gy_w(gu[y]['xwOBA']):.1f}" for i, y in enumerate(years)])
    parts.append(f'<polyline points="{pts_xw}" fill="none" stroke="{BLUE}" stroke-width="2.8"/>')
    parts.append(f'<polyline points="{pts_w}" fill="none" stroke="{CRIMSON}" stroke-width="2.8"/>')

    for i, y in enumerate(years):
        xi = gx(i)
        parts.append(f'<circle cx="{xi:.1f}" cy="{gy_w(gu[y]["xwOBA"]):.1f}" r="{4.8 if y==2026 else 3.6}" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<circle cx="{xi:.1f}" cy="{gy_w(gu[y]["woba"]):.1f}" r="{4.8 if y==2026 else 3.6}" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<text x="{xi:.1f}" y="{ry0+rh+16}" text-anchor="middle" font-size="10" font-weight="{"700" if y==2026 else "500"}" fill="{INK if y==2026 else MUTED}">{y}</text>')

    parts.append(f'<text x="{gx(3)+12:.1f}" y="{y_w26-10:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="{CRIMSON}">표면 .448 (BABIP .415 리그 1위)</text>')
    parts.append(f'<text x="{gx(3)+14:.1f}" y="{y_xw26+31:.1f}" text-anchor="end" font-size="9.3" font-weight="700" fill="{BLUE}" stroke="#FFFFFF" stroke-width="2.5" paint-order="stroke">스킬 xwOBA .412 (상위권 유지)</text>')
    mid_b = (y_w26 + y_xw26) / 2
    parts.append(f'<text x="{gx26:.1f}" y="{mid_b-1:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="{CRIMSON}">+36p</text>')
    parts.append(f'<text x="{gx26:.1f}" y="{mid_b+10:.1f}" text-anchor="middle" font-size="7.9" font-weight="600" fill="{CRIMSON}">BABIP 거품</text>')
    parts.append(f'<text x="{gx(1):.1f}" y="{gy_w(gu[2024]["xwOBA"])-9:.1f}" text-anchor="middle" font-size="8.6" font-weight="600" fill="{BLUE}">2024 xwOBA .451</text>')
    parts.append(f'<text x="{gx(0)+4:.1f}" y="{gy_w(gu[2023]["xwOBA"])+14:.1f}" font-size="8.6" fill="{BLUE}">.370</text>')

    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{RULE}" stroke-width="1"/>')
    parts.append(f'<line x1="{rx0}" y1="{ry0+rh+31}" x2="{rx0+16}" y2="{ry0+rh+31}" stroke="{CRIMSON}" stroke-width="2.6"/>')
    parts.append(f'<text x="{rx0+20}" y="{ry0+rh+34.5}" font-size="8.8" fill="{INK}">표면 wOBA</text>')
    parts.append(f'<line x1="{rx0+88}" y1="{ry0+rh+31}" x2="{rx0+104}" y2="{ry0+rh+31}" stroke="{BLUE}" stroke-width="2.6"/>')
    parts.append(f'<text x="{rx0+108}" y="{ry0+rh+34.5}" font-size="8.8" fill="{INK}">스킬 기대 xwOBA (Empirical-Bayes BABIP)</text>')

    # Bottom Full-Width Parity Reveal Banner
    parts.append(f'<rect x="24" y="{H-60}" width="{W-48}" height="32" rx="5" fill="{SUBTLE_BG}" stroke="{BLUE_SOFT}" stroke-width="0.9"/>')
    parts.append(f'<text x="{W/2:.1f}" y="{H-40.5}" text-anchor="middle" font-size="9.9" font-weight="700" fill="{NAVY}">2026 표면 WAR: 구자욱 5.60 vs 원태인 3.36 (+2.24 격차)  →  스킬 xWAR: 4.33 vs 4.31 (동급!)  →  2027 기대: 원태인 4.61 vs 구자욱 4.58</text>')

    parts.append(f'<text x="24" y="{H-10}" font-size="8.4" fill="{LIGHT}">출처: KBO 2023–2026 882,837구 3D 트래킹·스탯티즈. xERA(R²=0.620, N=156) 및 xwOBA(EB 사전 BABIP 회귀) 모형 자체 산출 (KU-SDA).</text>')
    render_svg_to_png("fig1_surface_vs_underlying_mispricing", svg_wrap(W, H, "".join(parts)), W, H)


# ==============================================================================
# FIG 2: High-Dimensional Vector Embedding PCA & 3-NN Uniqueness (Batters 10D | Starters 14D)
# ==============================================================================
def build_fig2():
    W, H = 760, 440
    parts = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(f'<text x="24" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.06em">FIG 02 · HIGH-DIMENSIONAL EMBEDDING &amp; UNIQUENESS</text>')
    parts.append(f'<text x="24" y="53" font-size="18.2" font-weight="700" fill="{INK}">벡터 공간에서 잰 대체 불가능성: 구자욱은 ‘상위 14% 유니콘’, 원태인은 ‘외국인급 정석’</text>')
    parts.append(f'<text x="24" y="72" font-size="11.2" fill="{MUTED}">2024–2026 ABS 시대 10차원 타격(N=125)·14차원 선발 투구(N=69) PCA 임베딩과 최근접 클론 탐색</text>')
    parts.append(f'<line x1="24" y1="84" x2="{W-24}" y2="84" stroke="{RULE}" stroke-width="0.8"/>')

    # --- PANEL A: 125 KBO Batters 10D PCA ---
    lx0, ly0, lw, lh = 52, 128, 320, 232
    bv = data["pca_batters"]["var_exp"]
    parts.append(f'<text x="24" y="106" font-size="12.2" font-weight="700" fill="{INK}">A. KBO 타자 125명 10차원 PCA ({bv[0]+bv[1]:.1f}% 설명)</text>')

    bxmin, bxmax = -6.0, 4.8
    bymin, bymax = -3.6, 5.1
    def bx(v): return lx0 + (v - bxmin) / (bxmax - bxmin) * lw
    def by(v): return ly0 + lh - (v - bymin) / (bymax - bymin) * lh

    for xv in [-4, -2, 0, 2, 4]:
        gx = bx(xv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ly0}" x2="{gx:.1f}" y2="{ly0+lh}" stroke="{RULE if xv==0 else GRID}" stroke-width="{0.9 if xv==0 else 0.7}"/>')
    for yv in [-2, 0, 2, 4]:
        gy = by(yv)
        parts.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0+lw}" y2="{gy:.1f}" stroke="{RULE if yv==0 else GRID}" stroke-width="{0.9 if yv==0 else 0.7}"/>')
    parts.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
    parts.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+16}" text-anchor="middle" font-size="9" fill="{MUTED}">← 거포·장신(PC1 {bv[0]:.1f}%) · 콘택트·단신 →</text>')
    parts.append(f'<text x="{lx0-12}" y="{ly0+lh/2:.1f}" text-anchor="middle" font-size="9" fill="{MUTED}" transform="rotate(-90 {lx0-12} {ly0+lh/2:.1f})">생산성·선구안 ↑ (PC2 {bv[1]:.1f}%)</text>')

    bpts = {r["name"]: r for r in data["pca_batters"]["points"]}
    gu_pt = bpts["구자욱"]
    gu_x, gu_y = bx(gu_pt["pc1"]), by(gu_pt["pc2"])

    # Draw subtle lines from Gu Ja-wook to top 4 clones
    clone_names_b = ["송성문", "로하스", "디아즈", "오스틴"]
    for cn in clone_names_b:
        cp = bpts[cn]
        parts.append(f'<line x1="{gu_x:.1f}" y1="{gu_y:.1f}" x2="{bx(cp["pc1"]):.1f}" y2="{by(cp["pc2"]):.1f}" stroke="{BLUE_SOFT}" stroke-width="1.3" stroke-dasharray="3,2"/>')

    # Background dots first
    special_b = {"구자욱", "송성문", "로하스", "디아즈", "오스틴", "김지찬", "김성윤", "김도영", "안현민", "데이비슨"}
    for r in data["pca_batters"]["points"]:
        if r["name"] in special_b:
            continue
        px, py = bx(max(bxmin+0.1, min(bxmax-0.1, r["pc1"]))), by(max(bymin+0.1, min(bymax-0.1, r["pc2"])))
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.6" fill="{STONE_LIGHT}" stroke="#FFFFFF" stroke-width="0.6"/>')

    # Highlighted dots + crisp non-overlapping labels
    b_labels = {
        "구자욱": (-7, -11, "end", BLUE, 5.4, "구자욱 (#18)"),
        "오스틴": (8, 3, "start", NAVY, 4.0, "오스틴"),
        "로하스": (-8, 5, "end", NAVY, 4.0, "로하스"),
        "송성문": (7, 4, "start", NAVY, 4.0, "송성문"),
        "디아즈": (-8, 8, "end", CRIMSON, 4.4, "디아즈"),
        "김지찬": (-6, 13, "end", CRIMSON, 4.4, "김지찬"),
        "김성윤": (6, -5, "start", CRIMSON, 4.2, "김성윤"),
        "김도영": (-7, -7, "end", STONE, 3.6, "김도영"),
        "안현민": (7, 3, "start", STONE, 3.6, "안현민"),
        "데이비슨": (7, -6, "start", STONE, 3.6, "데이비슨"),
    }
    for nm, (ox, oy, anc, col, rad, disp) in b_labels.items():
        r = bpts[nm]
        px, py = bx(r["pc1"]), by(r["pc2"])
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<text x="{px+ox:.1f}" y="{py+oy:.1f}" text-anchor="{anc}" font-size="{9.3 if nm=="구자욱" else 8.4}" font-weight="{"700" if nm in ("구자욱","디아즈","김지찬","김성윤") else "600"}" fill="{col if nm=="구자욱" else INK}" stroke="#FFFFFF" stroke-width="2.2" paint-order="stroke">{esc(disp)}</text>')

    # Badge inside bottom-left of Panel A
    parts.append(f'<rect x="{lx0+6}" y="{ly0+lh-38}" width="184" height="32" rx="4" fill="{SUBTLE_BG}" stroke="{BLUE_SOFT}" stroke-width="0.8"/>')
    parts.append(f'<text x="{lx0+12}" y="{ly0+lh-24}" font-size="8.6" font-weight="700" fill="{BLUE}">구자욱 유니크니스 #18/125 (상위 14%)</text>')
    parts.append(f'<text x="{lx0+12}" y="{ly0+lh-12}" font-size="8.0" fill="{MUTED}">3-NN 거리 2.41 (중앙값 1.70 · 국내 대체 불가)</text>')

    # --- PANEL B: 69 KBO Starters 14D PCA (Zoomed excluding extreme submarine Ko Young-pyo) ---
    rx0, ry0, rw, rh = 416, 128, 320, 232
    sv = data["pca_starters"]["var_exp"]
    parts.append(f'<text x="394" y="106" font-size="12.2" font-weight="700" fill="{INK}">B. KBO 선발 69명 14차원 PCA ({sv[0]+sv[1]:.1f}% 설명)</text>')

    sxmin, sxmax = -3.8, 4.4
    symin, symax = -2.8, 3.6
    def sx(v): return rx0 + (v - sxmin) / (sxmax - sxmin) * rw
    def sy(v): return ry0 + rh - (v - symin) / (symax - symin) * rh

    for xv in [-2, 0, 2, 4]:
        gx = sx(xv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ry0}" x2="{gx:.1f}" y2="{ry0+rh}" stroke="{RULE if xv==0 else GRID}" stroke-width="{0.9 if xv==0 else 0.7}"/>')
    for yv in [-2, 0, 2]:
        gy = sy(yv)
        parts.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0+rw}" y2="{gy:.1f}" stroke="{RULE if yv==0 else GRID}" stroke-width="{0.9 if yv==0 else 0.7}"/>')
    parts.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="none" stroke="{RULE}" stroke-width="0.8"/>')
    parts.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0+rh+16}" text-anchor="middle" font-size="9" fill="{MUTED}">← 강속구·포심형(PC1 {sv[0]:.1f}%) · 제구·변화구형 →</text>')
    parts.append(f'<text x="{rx0-12}" y="{ry0+rh/2:.1f}" text-anchor="middle" font-size="9" fill="{MUTED}" transform="rotate(-90 {rx0-12} {ry0+rh/2:.1f})">커맨드·이닝효율 ↑ (PC2 {sv[1]:.1f}%)</text>')

    spts = {r["name"]: r for r in data["pca_starters"]["points"]}
    wt_pt = spts["원태인"]
    wt_x, wt_y = sx(wt_pt["pc1"]), sy(wt_pt["pc2"])

    for cn in ["에르난데스", "양현종", "윌커슨", "최원태", "레예스"]:
        cp = spts[cn]
        parts.append(f'<line x1="{wt_x:.1f}" y1="{wt_y:.1f}" x2="{sx(cp["pc1"]):.1f}" y2="{sy(cp["pc2"]):.1f}" stroke="{BLUE_SOFT}" stroke-width="1.3" stroke-dasharray="3,2"/>')

    special_s = {"원태인", "에르난데스", "양현종", "윌커슨", "최원태", "레예스", "후라도", "폰세", "네일", "곽빈"}
    for r in data["pca_starters"]["points"]:
        if r["name"] in special_s or r["name"] == "고영표":
            continue
        if not (sxmin <= r["pc1"] <= sxmax and symin <= r["pc2"] <= symax):
            continue
        parts.append(f'<circle cx="{sx(r["pc1"]):.1f}" cy="{sy(r["pc2"]):.1f}" r="2.8" fill="{STONE_LIGHT}" stroke="#FFFFFF" stroke-width="0.6"/>')

    s_labels = {
        "원태인": (7, -8, "start", BLUE, 5.4, "원태인 (3.47cm)"),
        "에르난데스": (-7, -6, "end", NAVY, 4.0, "에르난데스"),
        "양현종": (-7, 9, "end", NAVY, 4.0, "양현종"),
        "윌커슨": (-7, -6, "end", NAVY, 4.0, "윌커슨"),
        "최원태": (7, 9, "start", CRIMSON, 4.3, "최원태(삼성)"),
        "레예스": (-2, 15, "middle", CRIMSON, 4.2, "레예스(삼성)"),
        "후라도": (7, -4, "start", CRIMSON, 4.2, "후라도(삼성)"),
        "폰세": (-7, -5, "end", STONE, 3.6, "폰세"),
        "네일": (2, -8, "middle", STONE, 3.6, "네일"),
        "곽빈": (-7, 4, "end", STONE, 3.6, "곽빈"),
    }
    for nm, (ox, oy, anc, col, rad, disp) in s_labels.items():
        r = spts[nm]
        px, py = sx(r["pc1"]), sy(r["pc2"])
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<text x="{px+ox:.1f}" y="{py+oy:.1f}" text-anchor="{anc}" font-size="{9.3 if nm=="원태인" else 8.3}" font-weight="{"700" if nm in ("원태인","최원태","레예스","후라도") else "600"}" fill="{col if nm=="원태인" else INK}" stroke="#FFFFFF" stroke-width="2.2" paint-order="stroke">{esc(disp)}</text>')

    # Badge inside bottom-right of Panel B
    parts.append(f'<rect x="{rx0+114}" y="{ry0+rh-38}" width="200" height="32" rx="4" fill="{SUBTLE_BG}" stroke="{BLUE_SOFT}" stroke-width="0.8"/>')
    parts.append(f'<text x="{rx0+120}" y="{ry0+rh-24}" font-size="8.6" font-weight="700" fill="{BLUE}">원태인 최근접 클론 7명 중 5명이 외국인!</text>')
    parts.append(f'<text x="{rx0+120}" y="{ry0+rh-12}" font-size="8.0" fill="{MUTED}">토종 클론은 양현종·최원태뿐 (3-NN 2.57)</text>')

    parts.append(f'<line x1="24" y1="{H-24}" x2="{W-24}" y2="{H-24}" stroke="{GRID}" stroke-width="0.8"/>')
    parts.append(f'<text x="24" y="{H-9}" font-size="8.4" fill="{LIGHT}">주: 점선은 원태인·구자욱의 고차원 유클리드 최근접 이웃(클론). 선발 PCA는 극단적 언더핸드 특이치(고영표 #1)를 제외하고 확대 표시 (KU-SDA).</text>')
    render_svg_to_png("fig2_vector_embedding_uniqueness", svg_wrap(W, H, "".join(parts)), W, H)


# ==============================================================================
# FIG 3: Hidden Externalities — ABS Elevator (Left) & Gu Absence Spillover (Right)
# ==============================================================================
def build_fig3():
    W, H = 760, 452
    parts = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(f'<text x="24" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.06em">FIG 03 · HIDDEN EXTERNALITIES &amp; CAUSAL SPILLOVER</text>')
    parts.append(f'<text x="24" y="53" font-size="18.2" font-weight="700" fill="{INK}">WAR에 안 찍히는 가치: KBO 유일 ‘ABS 엘리베이터’와 동료 연쇄 하락</text>')
    parts.append(f'<text x="24" y="72" font-size="11.2" fill="{MUTED}">10구단 연속 타자 ABS 존 12cm+ 급변 비율(좌) 및 구자욱 결장 54경기 시 삼성 동료 wOBA 연쇄 변화(우)</text>')
    parts.append(f'<line x1="24" y1="84" x2="{W-24}" y2="84" stroke="{RULE}" stroke-width="0.8"/>')

    # --- PANEL A: 10-Team ABS >=12cm Jump Rate + DiD Callout ---
    lx0, ly0, lw, lh = 70, 126, 286, 254
    parts.append(f'<text x="24" y="106" font-size="12.2" font-weight="700" fill="{INK}">A. 연속 타자 ABS 존 상단 12cm+ 급변 비율</text>')

    teams_j = data["abs_elevator"]["team_jumps"]
    max_j = 8.2
    row_h = lh / len(teams_j)

    for gv in [0, 2, 4, 6, 8]:
        gx = lx0 + gv / max_j * lw
        parts.append(f'<line x1="{gx:.1f}" y1="{ly0}" x2="{gx:.1f}" y2="{ly0+lh}" stroke="{RULE if gv==0 else GRID}" stroke-width="{1.0 if gv==0 else 0.8}"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ly0+lh+15}" text-anchor="middle" font-size="8.8" fill="{MUTED}">{gv}%</text>')

    for i, t in enumerate(teams_j):
        yc = ly0 + i * row_h + row_h / 2
        bw = max(t["pct_12cm"] / max_j * lw, 1.5 if t["pct_12cm"] > 0 else 0.8)
        is_ss = t["team"] == "삼성"
        col = BLUE if is_ss else (NAVY if i == 1 else STONE_LIGHT)
        fw = "700" if is_ss else "500"
        parts.append(f'<text x="{lx0-7}" y="{yc+3.5:.1f}" text-anchor="end" font-size="9.8" font-weight="{fw}" fill="{BLUE if is_ss else INK}">{esc(t["team"])}</text>')
        parts.append(f'<rect x="{lx0}" y="{yc-8:.1f}" width="{bw:.1f}" height="16" fill="{col}" rx="2.5"/>')
        lbl = f'{t["pct_12cm"]:.2f}% (평균 {t["mean_jump_cm"]:.1f}cm)' if is_ss else f'{t["pct_12cm"]:.2f}%'
        parts.append(f'<text x="{lx0+bw+5:.1f}" y="{yc+3.5:.1f}" font-size="8.6" font-weight="{fw}" fill="{BLUE if is_ss else MUTED}">{esc(lbl)}</text>')

    # DiD Callout Box in lower-right open area of Panel A
    parts.append(f'<rect x="{lx0+68}" y="{ly0+lh-112}" width="214" height="102" rx="5" fill="{SUBTLE_BG}" stroke="{BLUE_SOFT}" stroke-width="0.9"/>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-95}" font-size="9.0" font-weight="700" fill="{BLUE}">김지찬·김성윤(47cm) → 구자욱·디아즈(55cm)</text>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-81}" font-size="8.2" fill="{INK}">ABS 천장 +16cm(공 2.2개) 수직 점프 효과:</text>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-65}" font-size="8.3" fill="{MUTED}">• 2023 인간심판: 초·2구 볼 37.6% · 볼넷 7.1%</text>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-50}" font-size="8.4" font-weight="700" fill="{CRIMSON}">• 2024–26 ABS: 초·2구 볼 43.5% · 볼넷 12.6%</text>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-35}" font-size="8.0" fill="{MUTED}">  (타선수 뒤 10.1% 대비 +2.5%p · 낮은 볼 25.3%)</text>')
    parts.append(f'<text x="{lx0+77}" y="{ly0+lh-19}" font-size="7.9" fill="{NAVY}">→ 구자욱 이탈 시 삼성 유일 기하학 무기 약화</text>')

    # --- PANEL B: Teammate Spillover Dumbbell Chart (Gu IN vs Gu OUT, 2024-2026) ---
    rx0, ry0, rw, rh = 468, 152, 266, 228
    parts.append(f'<text x="404" y="106" font-size="12.2" font-weight="700" fill="{INK}">B. 구자욱 결장 시 동료 wOBA 연쇄 하락 (2024–26)</text>')

    # Controlled OLS Pill at top of Panel B
    ols_g = data["controlled_absence_ols"]["gu_rs"]
    ols_w = data["controlled_absence_ols"]["gu_win"]
    parts.append(f'<rect x="404" y="114" width="332" height="24" rx="4" fill="#FDF2F1" stroke="{CRIMSON_SOFT}" stroke-width="0.8"/>')
    parts.append(f'<text x="570" y="129.5" text-anchor="middle" font-size="8.9" font-weight="700" fill="{CRIMSON}">통제 회귀(연도·홈원정·상대승률): 구자욱 출전 시 +{ols_g["coef"]:.2f}점 (p={ols_g["p"]:.4f}) · 승률 +{ols_w["coef"]*100:.1f}%p</text>')

    spills = data["teammate_spillover"]
    wmin2, wmax2 = 0.215, 0.445
    def dx(v): return rx0 + (v - wmin2) / (wmax2 - wmin2) * rw

    for gv in [0.25, 0.30, 0.35, 0.40]:
        gx = dx(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ry0}" x2="{gx:.1f}" y2="{ry0+rh}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ry0+rh+15}" text-anchor="middle" font-size="8.8" fill="{MUTED}">.{int(round(gv*1000)):03d}</text>')

    rh_row = rh / len(spills)
    for i, r in enumerate(spills):
        yc = ry0 + i * rh_row + rh_row / 2
        x_in, x_out = dx(r["woba_in"]), dx(r["woba_out"])
        w_in_p = int(round(r["woba_in"] * 1000))
        w_out_p = int(round(r["woba_out"] * 1000))
        diff_p = w_out_p - w_in_p
        is_all = r["name"] == "동료 전체"
        if is_all:
            parts.append(f'<rect x="{rx0}" y="{yc-14:.1f}" width="{rw}" height="28" fill="{SUBTLE_BG}" rx="3"/>')
        parts.append(f'<text x="{rx0-8}" y="{yc+3.5:.1f}" text-anchor="end" font-size="9.8" font-weight="{"700" if is_all or abs(diff_p)>=35 else "500"}" fill="{INK}">{esc(r["name"])}</text>')
        # Connecting arrow bar
        parts.append(f'<line x1="{x_out:.1f}" y1="{yc:.1f}" x2="{x_in:.1f}" y2="{yc:.1f}" stroke="{CRIMSON_SOFT}" stroke-width="3.2"/>')
        parts.append(f'<circle cx="{x_in:.1f}" cy="{yc:.1f}" r="4.8" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<circle cx="{x_out:.1f}" cy="{yc:.1f}" r="4.8" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="1.1"/>')
        parts.append(f'<text x="{x_in+7:.1f}" y="{yc+3.3:.1f}" text-anchor="start" font-size="8.4" font-weight="700" fill="{BLUE}">.{w_in_p:03d}</text>')
        parts.append(f'<text x="{x_out-7:.1f}" y="{yc+3.3:.1f}" text-anchor="end" font-size="8.4" font-weight="700" fill="{CRIMSON}">.{w_out_p:03d}</text>')
        # Clean centered delta label right above the connecting bar (zero overlap with row name!)
        parts.append(f'<text x="{(x_in+x_out)/2:.1f}" y="{yc-7.2:.1f}" text-anchor="middle" font-size="7.9" font-weight="700" fill="{CRIMSON}" stroke="#FFFFFF" stroke-width="2" paint-order="stroke">{diff_p:+d}p</text>')

    # Legend for Panel B
    parts.append(f'<circle cx="{rx0+6}" cy="{ry0+rh+33}" r="4" fill="{BLUE}"/>')
    parts.append(f'<text x="{rx0+14}" y="{ry0+rh+36}" font-size="8.6" fill="{INK}">구자욱 출전 시 (376G)</text>')
    parts.append(f'<circle cx="{rx0+122}" cy="{ry0+rh+33}" r="4" fill="{CRIMSON}"/>')
    parts.append(f'<text x="{rx0+130}" y="{ry0+rh+36}" font-size="8.6" fill="{INK}">결장 시 (54G · 원정 .346)</text>')

    parts.append(f'<line x1="24" y1="{H-24}" x2="{W-24}" y2="{H-24}" stroke="{GRID}" stroke-width="0.8"/>')
    parts.append(f'<text x="24" y="{H-9}" font-size="8.4" fill="{LIGHT}">주: 결장 54경기 표본에는 구자욱 부상 이탈 시점의 단기 팀 슬럼프 변동이 일부 포함될 수 있어, 본문에서는 개인 xWAR(+4.6)과 외부효과를 분리 해석함 (KU-SDA).</text>')
    render_svg_to_png("fig3_hidden_externalities_abs_lapak", svg_wrap(W, H, "".join(parts)), W, H)


# ==============================================================================
# FIG 4: Samsung Dependence Collapse (Left) & 10,000-Run 2027 Monte Carlo (Right)
# ==============================================================================
def build_fig4():
    W, H = 760, 452
    parts = [f'<rect width="{W}" height="{H}" fill="{BG}"/>']

    parts.append(f'<text x="24" y="30" font-size="11" font-weight="700" fill="{BLUE}" letter-spacing="0.06em">FIG 04 · DEPTH BUFFER &amp; 2027 MONTE CARLO SIMULATION</text>')
    parts.append(f'<text x="24" y="53" font-size="18.2" font-weight="700" fill="{INK}">둘 다 빠져도 2023년으로 돌아가지 않는다 — 1만 회 2027 시뮬레이션</text>')
    parts.append(f'<text x="24" y="72" font-size="11.2" fill="{MUTED}">삼성 팀 WAR 중 원태인·구자욱 비중 하락(좌)과 2027년 5대 프런트 시나리오별 예상 승수·5강 확률(우)</text>')
    parts.append(f'<line x1="24" y1="84" x2="{W-24}" y2="84" stroke="{RULE}" stroke-width="0.8"/>')

    # --- PANEL A: Stacked Bar (Duo WAR vs Rest of Team WAR, 2023-2026) ---
    lx0, ly0, lw, lh = 56, 130, 278, 224
    parts.append(f'<text x="24" y="106" font-size="12.2" font-weight="700" fill="{INK}">A. 삼성 팀 WAR 성장과 2인 의존도 하락</text>')

    dep = data["dependence_trend"]
    ymax = 62.0
    def ay(v): return ly0 + lh - v / ymax * lh

    for gv in [0, 15, 30, 45, 60]:
        gy = ay(gv)
        parts.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0+lw}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{lx0-7}" y="{gy+3.5:.1f}" text-anchor="end" font-size="9.2" fill="{MUTED}">{gv}</text>')
    parts.append(f'<text x="{lx0-4}" y="{ly0-8}" text-anchor="end" font-size="8.8" font-weight="700" fill="{MUTED}">팀 WAR</text>')

    bw = 42
    for i, r in enumerate(dep):
        cx = lx0 + 36 + i * (lw - 72) / 3.0
        rest_war = r["tot_war"] - r["duo_war"]
        h_duo = r["duo_war"] / ymax * lh
        h_rest = rest_war / ymax * lh
        y_duo = ly0 + lh - h_duo
        y_top = y_duo - h_rest
        # Bottom segment: Won + Gu WAR (Crimson)
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{y_duo:.1f}" width="{bw}" height="{h_duo:.1f}" fill="{CRIMSON}" rx="2"/>')
        # Top segment: Rest of Roster WAR (Samsung Blue)
        parts.append(f'<rect x="{cx-bw/2:.1f}" y="{y_top:.1f}" width="{bw}" height="{h_rest:.1f}" fill="{BLUE if i==3 else BLUE_SOFT}" rx="2"/>')
        # Inside labels
        parts.append(f'<text x="{cx:.1f}" y="{y_duo + h_duo/2 + 3.5:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#FFFFFF">{r["duo_share_tot"]:.1f}%</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y_top - 16:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{INK}">{r["tot_war"]:.1f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{y_top - 5:.1f}" text-anchor="middle" font-size="8.2" fill="{MUTED}">({r["wins"]}승·{r["rank"]}위)</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ly0+lh+16}" text-anchor="middle" font-size="10" font-weight="{"700" if i==3 else "500"}" fill="{INK if i==3 else MUTED}">{r["year"]}</text>')

    parts.append(f'<line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="{RULE}" stroke-width="1"/>')
    parts.append(f'<rect x="{lx0}" y="{ly0+lh+24}" width="10" height="10" fill="{CRIMSON}" rx="1.5"/>')
    parts.append(f'<text x="{lx0+14}" y="{ly0+lh+32.5}" font-size="8.6" fill="{INK}">원태인+구자욱 비중 (31.3% → 17.5%)</text>')
    parts.append(f'<rect x="{lx0+168}" y="{ly0+lh+24}" width="10" height="10" fill="{BLUE}" rx="1.5"/>')
    parts.append(f'<text x="{lx0+182}" y="{ly0+lh+32.5}" font-size="8.6" fill="{INK}">나머지 로스터</text>')

    # Note pill in Panel A bottom
    parts.append(f'<rect x="{lx0}" y="{ly0+lh+41}" width="{lw}" height="21" rx="4" fill="{SUBTLE_BG}"/>')
    parts.append(f'<text x="{lx0+lw/2:.1f}" y="{ly0+lh+54.5}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{NAVY}">원태인 제외 토종 투수 0.9→14.2 WAR · 야수 뎁스 –0.3→+4.6</text>')

    # --- PANEL B: 10,000-Run Monte Carlo Forest Plot (5 Scenarios) ---
    rx0, ry0, rw, rh = 476, 138, 260, 216
    parts.append(f'<text x="364" y="106" font-size="12.2" font-weight="700" fill="{INK}">B. 2027 삼성 10,000회 몬테카를로 예상 승수 &amp; 5강 확률</text>')

    mc = data["mc_2027"]
    wmin3, wmax3 = 62.0, 91.0
    def mx(v): return rx0 + (v - wmin3) / (wmax3 - wmin3) * rw

    for gv in [65, 70, 75, 80, 85, 90]:
        gx = mx(gv)
        parts.append(f'<line x1="{gx:.1f}" y1="{ry0}" x2="{gx:.1f}" y2="{ry0+rh}" stroke="{GRID}" stroke-width="0.9"/>')
        parts.append(f'<text x="{gx:.1f}" y="{ry0+rh+16}" text-anchor="middle" font-size="9" fill="{MUTED}">{gv}승</text>')

    # 5th place playoff cutoff dashed vertical line (73.5W)
    x_cut = mx(73.5)
    parts.append(f'<line x1="{x_cut:.1f}" y1="{ry0-8}" x2="{x_cut:.1f}" y2="{ry0+rh}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{x_cut:.1f}" y="{ry0-13}" text-anchor="middle" font-size="8.4" font-weight="700" fill="{CRIMSON}">5강 컷(73.5승)</text>')

    short_labels = [
        ("둘 다 이탈\n(무보강)", CRIMSON),
        ("구자욱만 잔류\n(xWAR +4.6)", NAVY),
        ("원태인만 잔류\n(xWAR +4.6)", NAVY),
        ("이탈 + 분산대체\n(+7.8 WAR)", BLUE),
        ("둘 다 잔류\n(기준선)", STONE),
    ]
    rh_mc = rh / len(mc)
    for i, r in enumerate(mc):
        yc = ry0 + i * rh_mc + rh_mc / 2
        lbl, col = short_labels[i]
        l1, l2 = lbl.split("\n")
        parts.append(f'<text x="{rx0-8}" y="{yc-2:.1f}" text-anchor="end" font-size="9.2" font-weight="700" fill="{col if i in (0,3) else INK}">{esc(l1)}</text>')
        parts.append(f'<text x="{rx0-8}" y="{yc+9.5:.1f}" text-anchor="end" font-size="7.8" fill="{MUTED}">{esc(l2)}</text>')

        x10, xm, x90 = mx(r["p10_w"]), mx(r["mean_w"]), mx(r["p90_w"])
        parts.append(f'<line x1="{x10:.1f}" y1="{yc:.1f}" x2="{x90:.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="4.5" stroke-opacity="0.30" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{xm:.1f}" cy="{yc:.1f}" r="5.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')
        parts.append(f'<text x="{xm:.1f}" y="{yc-10:.1f}" text-anchor="middle" font-size="9.0" font-weight="700" fill="{col if i in (0,3) else INK}">{r["mean_w"]:.1f}승</text>')
        # Right-aligned PO probability pill
        px_pill = rx0 + rw - 42
        parts.append(f'<text x="{x90+5:.1f}" y="{yc+3.3:.1f}" text-anchor="start" font-size="8.4" font-weight="700" fill="{col}">5강 {r["po_prob"]:.0f}%</text>')

    parts.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0+rh}" stroke="{RULE}" stroke-width="1"/>')
    parts.append(f'<rect x="364" y="{ry0+rh+26}" width="372" height="36" rx="4" fill="{SUBTLE_BG}" stroke="{RULE}" stroke-width="0.7"/>')
    parts.append(f'<text x="372" y="{ry0+rh+40}" font-size="8.5" font-weight="700" fill="{NAVY}">분산 대체(+7.8 WAR): 이재현 풀타임(+1.8) · 김영웅 반등(+1.2)</text>')
    parts.append(f'<text x="372" y="{ry0+rh+53}" font-size="8.4" fill="{MUTED}">라팍 면역 선발(+2.5) · 원정 고출루 외야(+2.3) → 78.7승 (5강 85.8%)</text>')

    parts.append(f'<line x1="24" y1="{H-24}" x2="{W-24}" y2="{H-24}" stroke="{GRID}" stroke-width="0.8"/>')
    parts.append(f'<text x="24" y="{H-9}" font-size="8.4" fill="{LIGHT}">모형: 2023–2026 KBO 40개 팀-시즌 승수 회귀(R²=0.832, RMSE=4.22승) 기반 10,000회 시뮬레이션. 막대는 10–90% 신뢰구간 (KU-SDA).</text>')
    render_svg_to_png("fig4_front_office_decision_and_2027_mc", svg_wrap(W, H, "".join(parts)), W, H)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("All 4 Samsung FA valuation charts built successfully!")
