#!/usr/bin/env python3
"""
Authentic Python / Matplotlib Data-Analyst Figures for Samsung Lions FA Valuation (2023-2026 KBO).
Clean Tufte / FanGraphs / R&D notebook aesthetic — zero infographic pill boxes, zero AI templates.
Outputs high-DPI PNG (240 DPI) + crisp SVG to KU_SDA_매거진_삼성FA가치평가/charts/.
"""
import json
import os
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import font_manager
from scipy.stats import gaussian_kde, norm

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRATCH = REPO_ROOT / "outputs" / "data"
FONTS_DIR = pathlib.Path(os.environ.get("PRETENDARD_FONT_DIR", "./fonts"))
OUT_DIR = REPO_ROOT / "magazine" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Register Pretendard fonts cleanly in Matplotlib
for ttf in sorted(FONTS_DIR.glob("Pretendard-*.ttf")):
    font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "font.family": "Pretendard",
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.8,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "text.color": "#1A1D24",
    "grid.color": "#E5E9F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "svg.fonttype": "path",
})

# Understated Statistical Palette
BLUE = "#0B55A6"        # Samsung focus
NAVY = "#1E2D44"        # Secondary dark
BRICK = "#B83B33"       # Divergence / alert
AMBER = "#C67B1E"       # Foreign starter markers
SLATE = "#64748B"       # Muted annotation
GREY = "#94A3B8"        # League background
LIGHT_GREY = "#CBD5E1"  # Soft fills

data = json.loads((SCRATCH / "samsung_fa_valuation_verified.json").read_text(encoding="utf-8"))


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(direction="out", length=3.5, width=0.8, colors="#4B5563")
    if grid_axis:
        ax.grid(True, axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


def save_fig(fig, name: str):
    png_p = OUT_DIR / f"{name}.png"
    svg_p = OUT_DIR / f"{name}.svg"
    fig.savefig(png_p, dpi=240, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {name}: {png_p.stat().st_size//1024} KB (PNG) / {svg_p.stat().st_size//1024} KB (SVG)")


# ==============================================================================
# FIG 1: 2x2 Diagnostic Panel — Surface vs Expected Process & 2026 League Context
# ==============================================================================
def build_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.1), gridspec_kw={"hspace": 0.42, "wspace": 0.28})
    years = [2023, 2024, 2025, 2026]
    wt = {r["year"]: r for r in data["won_taein"]["seasons"]}
    gu = {r["year"]: r for r in data["gu_jawook"]["seasons"]}

    # (a) Won Tae-in ERA vs xERA & FIP
    ax = axes[0, 0]
    clean_ax(ax, "y")
    era = [wt[y]["ERA"] for y in years]
    xera = [wt[y]["xERA"] for y in years]
    fip = [wt[y]["FIP"] for y in years]

    ax.plot(years, fip, color="#8FA9C9", ls="--", lw=1.6, marker="o", ms=4.5, mfc="#FFFFFF", mec=NAVY, mew=1.1, label="FIP", zorder=3)
    ax.plot(years, xera, color=BLUE, lw=2.3, marker="o", ms=5.8, label="기대 xERA", zorder=4)
    ax.plot(years, era, color=BRICK, lw=2.3, marker="o", ms=5.8, label="실제 ERA", zorder=5)
    ax.fill_between(years, xera, era, where=np.array(era) > np.array(xera), interpolate=True, color=BRICK, alpha=0.13, zorder=2)

    ax.annotate("ERA 4.52", xy=(2026, era[-1]), xytext=(2026.09, era[-1]), va="center", ha="left", fontsize=8.6, fontweight="bold", color=BRICK)
    ax.annotate("xERA 3.56", xy=(2026, xera[-1]), xytext=(2026.09, xera[-1] + 0.04), va="center", ha="left", fontsize=8.6, fontweight="bold", color=BLUE)
    ax.annotate("FIP 3.46", xy=(2026, fip[-1]), xytext=(2026.09, fip[-1] - 0.10), va="center", ha="left", fontsize=8.2, color=NAVY)
    ax.text(2025.84, 4.02, "+0.96", fontsize=8.3, fontweight="bold", color=BRICK, ha="center")

    ax.set_title("(a) 원태인 연도별 실제 ERA 대 기대 xERA · FIP", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks(years)
    ax.set_xlim(2022.82, 2026.82)
    ax.set_ylim(2.9, 5.05)
    ax.set_ylabel("평균자책점 (낮을수록 우수)", fontsize=8.8, color=SLATE)
    ax.legend(frameon=False, loc="lower left", ncol=3, fontsize=8.3, handlelength=1.8, columnspacing=1.0)

    # (b) 2026 KBO Qualified Starters (N=41): xERA vs Actual ERA
    ax = axes[0, 1]
    clean_ax(ax, "both")
    sp26 = data["scatter_2026_starters"]
    xs = np.array([r["xERA"] for r in sp26])
    ys = np.array([r["ERA"] for r in sp26])
    names = [r["name"] for r in sp26]

    lo, hi = 2.4, 6.2
    ax.plot([lo, hi], [lo, hi], color="#64748B", ls="--", lw=1.0, zorder=1)
    ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=BRICK, alpha=0.04, zorder=0)

    for x, y, nm in zip(xs, ys, names):
        if nm == "원태인":
            continue
        ax.scatter(x, y, s=34, color=GREY, alpha=0.65, edgecolors="#FFFFFF", linewidths=0.6, zorder=3)

    wt_pt = [r for r in sp26 if r["name"] == "원태인"][0]
    ax.plot([wt_pt["xERA"], wt_pt["xERA"]], [wt_pt["xERA"], wt_pt["ERA"]], color=BLUE, ls=":", lw=1.4, zorder=4)
    ax.scatter(wt_pt["xERA"], wt_pt["ERA"], s=78, color=BLUE, edgecolors="#FFFFFF", linewidths=1.2, zorder=6)
    ax.annotate("원태인\n(xERA 3.56, ERA 4.52)", xy=(wt_pt["xERA"], wt_pt["ERA"]),
                xytext=(2.58, 5.18), fontsize=8.5, fontweight="bold", color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.9))

    # Label 2 muted context anchors (unluckiest / luckiest)
    for r in sp26:
        if r["name"] == "오원석":
            ax.annotate("오원석", xy=(r["xERA"], r["ERA"]), xytext=(r["xERA"]+0.10, r["ERA"]+0.08), fontsize=7.8, color=SLATE)
        elif r["name"] == "타케다" and r["ERA"] <= 6.2:
            ax.annotate("타케다", xy=(r["xERA"], r["ERA"]), xytext=(r["xERA"]-0.3, r["ERA"]-0.25), fontsize=7.8, color=SLATE)
    ax.text(2.55, 5.88, "불운 구간 (ERA > xERA)", fontsize=8.0, color=BRICK, alpha=0.85)
    ax.text(4.55, 2.62, "행운 구간 (ERA < xERA)", fontsize=8.0, color=SLATE)

    ax.set_title("(b) 2026 규정이닝 선발 41명: 기대 xERA 대 실제 ERA", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax.set_xlabel("기대 xERA (R²=0.620 모형)", fontsize=8.8, color=SLATE)
    ax.set_ylabel("실제 ERA", fontsize=8.8, color=SLATE)
    ax.set_xlim(2.45, 5.85)
    ax.set_ylim(2.45, 6.15)

    # (c) Gu Ja-wook wOBA vs Skill xwOBA
    ax = axes[1, 0]
    clean_ax(ax, "y")
    woba = [gu[y]["woba"] for y in years]
    xwoba = [gu[y]["xwOBA"] for y in years]

    ax.plot(years, xwoba, color=BLUE, lw=2.3, marker="o", ms=5.8, label="스킬 기대 xwOBA", zorder=4)
    ax.plot(years, woba, color=BRICK, lw=2.3, marker="o", ms=5.8, label="표면 wOBA", zorder=5)
    ax.fill_between(years, xwoba, woba, where=np.array(woba) > np.array(xwoba), interpolate=True, color=BRICK, alpha=0.13, zorder=2)

    ax.annotate("wOBA .448", xy=(2026, woba[-1]), xytext=(2026.09, woba[-1]), va="center", ha="left", fontsize=8.6, fontweight="bold", color=BRICK)
    ax.annotate("xwOBA .412", xy=(2026, xwoba[-1]), xytext=(2026.09, xwoba[-1]), va="center", ha="left", fontsize=8.6, fontweight="bold", color=BLUE)
    ax.text(2025.84, 0.425, "+36p", fontsize=8.2, fontweight="bold", color=BRICK, ha="center")

    ax.set_title("(c) 구자욱 연도별 표면 wOBA 대 스킬 xwOBA", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax.set_xticks(years)
    ax.set_xlim(2022.82, 2026.92)
    ax.set_ylim(0.352, 0.472)
    ax.set_yticks([0.36, 0.39, 0.42, 0.45])
    ax.set_yticklabels([".360", ".390", ".420", ".450"])
    ax.set_ylabel("wOBA (높을수록 우수)", fontsize=8.8, color=SLATE)
    ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=8.3, handlelength=1.8)

    # (d) 2026 KBO Qualified Batters (N=95): BABIP Distribution Histogram + KDE
    ax = axes[1, 1]
    clean_ax(ax, "y")
    b26 = data["dist_2026_batters"]
    babips = np.array([r["babip"] for r in b26])
    gu_babip = [r["babip"] for r in b26 if r["name"] == "구자욱"][0]
    med_babip = float(np.median(babips))

    bins = np.linspace(0.22, 0.43, 18)
    ax.hist(babips, bins=bins, density=True, color=LIGHT_GREY, edgecolor="#FFFFFF", linewidth=0.8, alpha=0.85, zorder=2)
    xgrid = np.linspace(0.215, 0.435, 250)
    kde = gaussian_kde(babips, bw_method=0.38)
    ax.plot(xgrid, kde(xgrid), color=NAVY, lw=1.8, zorder=3)

    ax.axvline(med_babip, color=SLATE, ls=":", lw=1.2, zorder=4)
    ax.text(med_babip - 0.004, 12.6, f"중앙값 .{int(round(med_babip*1000)):03d}", ha="right", fontsize=8.2, color=SLATE)

    ax.axvline(gu_babip, color=BRICK, ls="-", lw=1.8, zorder=5)
    ax.scatter([gu_babip], [0.4], color=BRICK, s=46, zorder=6)
    ax.annotate(f"구자욱 .{int(round(gu_babip*1000)):03d}\n(95명 중 1위)", xy=(gu_babip, 4.2),
                xytext=(0.356, 9.8), fontsize=8.6, fontweight="bold", color=BRICK,
                arrowprops=dict(arrowstyle="-", color=BRICK, lw=0.9))

    ax.set_title("(d) 2026 규정타석 타자 95명: 인플레이 타율(BABIP) 분포", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax.set_xlabel("2026 BABIP", fontsize=8.8, color=SLATE)
    ax.set_ylabel("밀도 (Density)", fontsize=8.8, color=SLATE)
    ax.set_xlim(0.22, 0.435)
    ax.set_xticks([0.25, 0.30, 0.35, 0.40])
    ax.set_xticklabels([".250", ".300", ".350", ".400"])

    fig.suptitle("표면 성적과 기대 성적의 엇갈림: 원태인의 불운과 구자욱의 BABIP 과열 (2023–2026)",
                 x=0.06, y=0.995, ha="left", fontsize=13.5, fontweight="bold", color="#111827")
    fig.text(0.06, 0.948, "2026 표면 WAR 격차(5.60 vs 3.36)는 운을 제거한 스킬 xWAR(4.33 vs 4.31)과 2027 기대 xWAR(원태인 4.61 vs 구자욱 4.58)에서 사라진다.",
             ha="left", fontsize=9.4, color=SLATE)
    fig.text(0.06, 0.015, "자료: 2023–2026 KBO 정규시즌 882,837구 3D 트래킹 및 스탯티즈 통합 분석.",
             ha="left", fontsize=8.1, color="#94A3B8")
    save_fig(fig, "fig1_surface_vs_underlying_mispricing")


# ==============================================================================
# FIG 2: 1x2 PCA Embedding with 2D KDE Density Contours & Domestic/Foreign Split
# ==============================================================================
def build_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 5.0), gridspec_kw={"wspace": 0.24})

    # (a) 125 KBO Batters 8D Repeatable Skill PCA (72.1% var explained)
    clean_ax(ax1, "both")
    bv = data["pca_batters"]["var_exp"]
    bpts_list = data["pca_batters"]["points"]
    bpts = {r["name"]: r for r in bpts_list}

    bx = np.array([r["pc1"] for r in bpts_list])
    by = np.array([r["pc2"] for r in bpts_list])
    xx, yy = np.mgrid[-5.6:4.4:100j, -4.2:4.2:100j]
    kde_b = gaussian_kde(np.vstack([bx, by]), bw_method=0.45)
    zz = kde_b(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    ax1.contour(xx, yy, zz, levels=5, colors="#CBD5E1", linewidths=0.8, alpha=0.85, zorder=1)

    ax1.axhline(0, color="#CBD5E1", lw=0.8, zorder=1)
    ax1.axvline(0, color="#CBD5E1", lw=0.8, zorder=1)

    gu = bpts["구자욱"]
    clones_b = ["로하스", "디아즈", "송성문", "오스틴"]
    for cn in clones_b:
        cp = bpts[cn]
        ax1.plot([gu["pc1"], cp["pc1"]], [gu["pc2"], cp["pc2"]], color=BLUE, ls="--", lw=1.0, alpha=0.58, zorder=2)

    special_b = {"구자욱", "로하스", "디아즈", "송성문", "오스틴", "김지찬", "김성윤", "김도영", "안현민"}
    bg_b = [r for r in bpts_list if r["name"] not in special_b]
    ax1.scatter([r["pc1"] for r in bg_b], [r["pc2"] for r in bg_b], s=26, color="#CBD5E1", edgecolors="#FFFFFF", linewidths=0.5, zorder=3)

    for nm in ["로하스", "송성문", "오스틴"]:
        r = bpts[nm]
        ax1.scatter(r["pc1"], r["pc2"], s=44, color=NAVY, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)
    for nm in ["디아즈", "김지찬", "김성윤"]:
        r = bpts[nm]
        ax1.scatter(r["pc1"], r["pc2"], s=48, color=BRICK, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)
    for nm in ["김도영", "안현민"]:
        r = bpts[nm]
        ax1.scatter(r["pc1"], r["pc2"], s=32, color=SLATE, edgecolors="#FFFFFF", linewidths=0.8, zorder=4)
    ax1.scatter(gu["pc1"], gu["pc2"], s=92, color=BLUE, edgecolors="#FFFFFF", linewidths=1.3, zorder=6)

    offsets_b = {
        "구자욱": (0.24, 0.14, "left", BLUE, "bold", "구자욱 (#21/125)"),
        "오스틴": (-0.24, 0.22, "right", NAVY, "normal", "오스틴"),
        "로하스": (-0.24, -0.10, "right", NAVY, "normal", "로하스"),
        "송성문": (0.22, -0.04, "left", NAVY, "normal", "송성문"),
        "디아즈": (-0.24, -0.15, "right", BRICK, "bold", "디아즈"),
        "김성윤": (0.00, -0.38, "center", BRICK, "bold", "김성윤"),
        "김지찬": (0.00, 0.34, "center", BRICK, "bold", "김지찬"),
        "김도영": (-0.22, 0.15, "right", SLATE, "normal", "김도영"),
        "안현민": (0.24, 0.04, "left", SLATE, "normal", "안현민"),
    }
    for nm, (dx, dy, ha, col, fw, txt) in offsets_b.items():
        r = bpts[nm]
        ax1.text(r["pc1"] + dx, r["pc2"] + dy, txt, ha=ha, va="center", fontsize=8.3 if nm != "구자욱" else 8.7, fontweight=fw, color=col, zorder=7)

    ax1.set_title(f"(a) KBO 타자 125명 8차원 스킬 PCA ({bv[0]+bv[1]:.1f}% 설명)", loc="left", fontsize=10.3, fontweight="bold", pad=10)
    ax1.set_xlabel(f"← 장타·장신 (PC1 {bv[0]:.1f}%) · 콘택트·단신 →", fontsize=8.5, color=SLATE)
    ax1.set_ylabel(f"선구안·생산성 ↑ (PC2 {bv[1]:.1f}%)", fontsize=8.5, color=SLATE)
    ax1.set_xlim(-5.5, 4.35)
    ax1.set_ylim(-4.1, 4.15)

    # (b) 68 KBO Starters 10D Skill+Command PCA (69.9% var explained) — Domestic vs Foreign
    clean_ax(ax2, "both")
    sv = data["pca_starters"]["var_exp"]
    spts_list = data["pca_starters"]["points"]
    spts = {r["name"]: r for r in spts_list}

    sx = np.array([r["pc1"] for r in spts_list])
    sy = np.array([r["pc2"] for r in spts_list])
    xx2, yy2 = np.mgrid[-4.2:6.2:100j, -6.5:4.5:100j]
    kde_s = gaussian_kde(np.vstack([sx, sy]), bw_method=0.48)
    zz2 = kde_s(np.vstack([xx2.ravel(), yy2.ravel()])).reshape(xx2.shape)
    ax2.contour(xx2, yy2, zz2, levels=5, colors="#CBD5E1", linewidths=0.8, alpha=0.85, zorder=1)

    ax2.axhline(0, color="#CBD5E1", lw=0.8, zorder=1)
    ax2.axvline(0, color="#CBD5E1", lw=0.8, zorder=1)

    wt = spts["원태인"]
    clones_s = ["레예스", "켈리", "류현진", "로건", "구창모", "후라도"]
    for cn in clones_s:
        cp = spts[cn]
        ax2.plot([wt["pc1"], cp["pc1"]], [wt["pc2"], cp["pc2"]], color=BLUE, ls="--", lw=1.0, alpha=0.55, zorder=2)

    dom_pts = [r for r in spts_list if (not r["is_foreign"]) and r["name"] != "원태인"]
    for_pts = [r for r in spts_list if r["is_foreign"]]

    ax2.scatter([r["pc1"] for r in dom_pts], [r["pc2"] for r in dom_pts],
                s=34, marker="o", color="#94A3B8", alpha=0.72, edgecolors="#FFFFFF", linewidths=0.6, label=f"토종 선발 ({len(dom_pts)}명)", zorder=3)
    ax2.scatter([r["pc1"] for r in for_pts], [r["pc2"] for r in for_pts],
                s=44, marker="^", color=AMBER, alpha=0.85, edgecolors="#FFFFFF", linewidths=0.6, label=f"외국인 선발 ({len(for_pts)}명)", zorder=4)
    ax2.scatter(wt["pc1"], wt["pc2"], s=96, marker="o", color=BLUE, edgecolors="#FFFFFF", linewidths=1.3, label="원태인", zorder=6)

    offsets_s = {
        "원태인": (-0.28, -0.02, "right", BLUE, "bold", "원태인 (터널링 3.47cm)"),
        "레예스": (0.28, -0.10, "left", "#8A530D", "normal", "레예스"),
        "켈리": (-0.24, 0.20, "right", "#8A530D", "normal", "켈리"),
        "류현진": (-0.12, 0.44, "center", NAVY, "bold", "류현진"),
        "로건": (0.18, -0.34, "left", "#8A530D", "normal", "로건"),
        "구창모": (-0.28, -0.32, "right", NAVY, "bold", "구창모"),
        "후라도": (0.24, -0.02, "left", "#8A530D", "normal", "후라도"),
        "톨허스트": (0.28, 0.08, "left", "#8A530D", "normal", "톨허스트"),
        "폰세": (-0.20, 0.34, "right", "#8A530D", "normal", "폰세"),
        "네일": (0.24, -0.04, "left", "#8A530D", "normal", "네일"),
        "곽빈": (0.22, -0.10, "left", SLATE, "normal", "곽빈"),
    }
    for nm, (dx, dy, ha, col, fw, txt) in offsets_s.items():
        if nm not in spts:
            continue
        r = spts[nm]
        ax2.text(r["pc1"] + dx, r["pc2"] + dy, txt, ha=ha, va="center", fontsize=8.1 if nm != "원태인" else 8.6, fontweight=fw, color=col, zorder=7)

    ax2.set_title("(b) KBO 선발 68명 10차원 투구 역량 PCA (69.9% 설명)", loc="left", fontsize=10.3, fontweight="bold", pad=10)
    ax2.set_xlabel(f"구위·탈삼진 → (PC1 {sv[0]:.1f}%)", fontsize=8.5, color=SLATE)
    ax2.set_ylabel(f"커맨드·제구 ↑ (PC2 {sv[1]:.1f}%)", fontsize=8.5, color=SLATE)
    ax2.set_xlim(-4.1, 6.1)
    ax2.set_ylim(-5.6, 4.1)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.2, handletextpad=0.4)

    fig.suptitle("고차원 스킬 벡터 임베딩과 대체 불가능성 (2024–2026 ABS 시대)",
                 x=0.06, y=1.045, ha="left", fontsize=13.4, fontweight="bold", color="#111827")
    fig.text(0.06, 0.975, f"클론 거리는 8D·10D 원본 공간(분산 100%) 기준이며 2D 투영 거리 보존도는 타자 r={data['pca_batters']['dist_r']:.2f} · 선발 r={data['pca_starters']['dist_r']:.2f}이다.",
             ha="left", fontsize=9.1, color=SLATE)
    fig.text(0.06, -0.02, "주: 등고선은 2D KDE 밀도. 타자는 노이즈 BABIP를 제외한 8개 스킬 지표, 선발은 언더핸드 특이치(고영표) 제외 68명의 10개 연속 역량 지표 기반.",
             ha="left", fontsize=8.0, color="#94A3B8")
    save_fig(fig, "fig2_vector_embedding_uniqueness")


# ==============================================================================
# FIG 3: 1x2 ABS Zone Jump Rate (Left) + Cleveland Paired Dot Plot (Right)
# ==============================================================================
def build_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.8), gridspec_kw={"wspace": 0.34, "width_ratios": [1.0, 1.08]})

    # (a) 10-team consecutive |Δsz_top| >= 12cm
    clean_ax(ax1, "x")
    tj = data["abs_elevator"]["team_jumps"]
    teams = [r["team"] for r in tj][::-1]
    vals = [r["pct_12cm"] for r in tj][::-1]
    colors = [BLUE if t == "삼성" else ("#475569" if t == "SSG" else LIGHT_GREY) for t in teams]

    y_pos = np.arange(len(teams))
    ax1.barh(y_pos, vals, height=0.62, color=colors, zorder=3)
    for y, v, t in zip(y_pos, vals, teams):
        txt = f"{v:.2f}% (평균 4.8cm)" if t == "삼성" else f"{v:.2f}%"
        ax1.text(v + 0.14, y, txt, va="center", ha="left",
                 fontsize=8.5 if t != "삼성" else 8.8,
                 fontweight="bold" if t == "삼성" else "normal",
                 color=BLUE if t == "삼성" else SLATE)

    # Plain understated note in empty lower-right quadrant — 2-stage league proof + Samsung benefit
    lp = data["abs_elevator"]["league_p12"]
    ax1.text(2.15, 3.15, "KBO 전체 초·2구 검증 (2024–26, 동일 투수)", fontsize=8.1, fontweight="bold", color=NAVY)
    ax1.text(2.15, 2.38, f"• 존 +10cm 급상승: 낮은 볼 {lp['up_10cm']['too_low_pct']:.1f}% (평탄 {lp['flat_3cm']['too_low_pct']:.1f}%)", fontsize=7.8, fontweight="bold", color=BRICK)
    ax1.text(2.15, 1.65, f"• 존 -10cm 급하강: 낮은 볼 {lp['down_10cm']['too_low_pct']:.1f}% (p=0.00003)", fontsize=7.8, color=SLATE)
    ax1.text(2.15, 0.88, f"• 전체 볼: {lp['up_10cm']['ball_pct']:.1f}% vs {lp['flat_3cm']['ball_pct']:.1f}% (p=0.00025)", fontsize=7.8, color=SLATE)
    ax1.text(2.15, 0.12, "→ 삼성 구자욱·디아즈(단신 뒤): 볼넷 7.1%→12.6%", fontsize=7.8, fontweight="bold", color=BLUE)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(teams)
    for lbl in ax1.get_yticklabels():
        if lbl.get_text() == "삼성":
            lbl.set_fontweight("bold")
            lbl.set_color(BLUE)
    ax1.set_xlim(0, 9.6)
    ax1.set_xticks([0, 2, 4, 6, 8])
    ax1.set_xticklabels(["0%", "2%", "4%", "6%", "8%"])
    ax1.set_xlabel("연속 타자 ABS 존 상단 12cm 이상 급변 비율", fontsize=8.6, color=SLATE)
    ax1.set_title("(a) 10구단 ABS 엘리베이터 발생 비율 (2024–2026)", loc="left", fontsize=10.5, fontweight="bold", pad=10)

    # (b) Cleveland Paired Dot Plot — Teammate wOBA when Gu plays vs sits
    clean_ax(ax2, "x")
    spills = data["teammate_spillover"][::-1]
    y2 = np.arange(len(spills))

    for i, r in enumerate(spills):
        w_in = r["woba_in"]
        w_out = r["woba_out"]
        diff_p = int(round(w_out * 1000)) - int(round(w_in * 1000))
        if r["name"] == "동료 전체":
            ax2.axhspan(i - 0.36, i + 0.36, color="#F1F5F9", zorder=0)
        ax2.plot([w_out, w_in], [i, i], color="#DCA39E", lw=2.4, zorder=2)
        ax2.scatter(w_in, i, s=64, color=BLUE, edgecolors="#FFFFFF", linewidths=1.0,
                    label="구자욱 출전 (376G)" if i == 0 else None, zorder=4)
        ax2.scatter(w_out, i, s=64, color=BRICK, edgecolors="#FFFFFF", linewidths=1.0,
                    label="구자욱 결장 (54G)" if i == 0 else None, zorder=4)
        ax2.text(w_in + 0.006, i, f".{int(round(w_in*1000)):03d}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=BLUE)
        ax2.text(w_out - 0.006, i, f".{int(round(w_out*1000)):03d}", va="center", ha="right", fontsize=8.3, fontweight="bold", color=BRICK)
        ax2.text((w_in + w_out) / 2, i + 0.24, f"{diff_p:+d}p", va="bottom", ha="center", fontsize=7.9, fontweight="bold", color=BRICK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([r["name"] for r in spills])
    for lbl in ax2.get_yticklabels():
        if lbl.get_text() in ("동료 전체", "김영웅", "김성윤", "디아즈"):
            lbl.set_fontweight("bold")
    ax2.set_xlim(0.220, 0.440)
    ax2.set_ylim(-0.65, len(spills) - 0.15)
    ax2.set_xticks([0.25, 0.30, 0.35, 0.40])
    ax2.set_xticklabels([".250", ".300", ".350", ".400"])
    ax2.set_xlabel("동료 타자 wOBA", fontsize=8.6, color=SLATE)
    ax2.set_title("(b) 구자욱 결장 54경기 시 동료 wOBA 변화", loc="left", fontsize=10.5, fontweight="bold", pad=16)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.03), ncol=2, fontsize=8.1, handletextpad=0.3, columnspacing=1.0)

    fig.suptitle("개인 WAR에 잡히지 않는 팀 외부효과: ABS 기하학과 타선 연쇄 하락",
                 x=0.06, y=1.05, ha="left", fontsize=13.4, fontweight="bold", color="#111827")
    fig.text(0.06, 0.978, "연도·홈원정·상대승률을 통제한 회귀(430경기)에서 구자욱 출전 경기는 팀 득점 +1.53점(p=0.0035), 승률 +18.5%p(p=0.0118) 높았다.",
             ha="left", fontsize=9.1, color=SLATE)
    fig.text(0.06, -0.03, "주: 결장 54경기 표본에는 단기 팀 슬럼프 변동이 일부 포함될 수 있어 시뮬레이션에서는 개인 xWAR(+4.6)과 분리해 반영함.",
             ha="left", fontsize=8.0, color="#94A3B8")
    save_fig(fig, "fig3_hidden_externalities_abs_lapak")


# ==============================================================================
# FIG 4: Stacked Team WAR (Left) + 10,000-Run Monte Carlo Ridgeline KDE (Right)
# ==============================================================================
def build_fig4():
    fig = plt.figure(figsize=(10.8, 5.15))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.38], wspace=0.30)

    # (a) Samsung Team WAR Growth & Duo Share
    ax1 = fig.add_subplot(gs[0])
    clean_ax(ax1, "y")
    dep = data["dependence_trend"]
    yrs = [r["year"] for r in dep]
    duo = np.array([r["duo_war"] for r in dep])
    rest = np.array([r["tot_war"] - r["duo_war"] for r in dep])

    x = np.arange(len(yrs))
    ax1.bar(x, duo, width=0.52, color=BRICK, alpha=0.88, label="원태인 + 구자욱", zorder=3)
    ax1.bar(x, rest, width=0.52, bottom=duo, color=[LIGHT_GREY, LIGHT_GREY, LIGHT_GREY, BLUE], label="나머지 로스터", zorder=3)

    for i, r in enumerate(dep):
        ax1.text(i, duo[i] / 2, f"{r['duo_share_tot']:.1f}%", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF", zorder=4)
        ax1.text(i, r["tot_war"] + 1.3, f"{r['tot_war']:.1f}\n({r['wins']}승·{r['rank']}위)",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold" if i == 3 else "normal",
                 color="#111827" if i == 3 else SLATE)

    ax1.set_xticks(x)
    ax1.set_xticklabels([str(y) for y in yrs])
    ax1.set_ylim(0, 64)
    ax1.set_yticks([0, 15, 30, 45, 60])
    ax1.set_ylabel("팀 합산 WAR", fontsize=8.8, color=SLATE)
    ax1.set_title("(a) 삼성 팀 WAR 성장과 2인 비중 하락", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.3)

    # (b) 10,000-Run Monte Carlo Ridgeline Density Plot (Exact win_model + cutoff 73.5W)
    ax2 = fig.add_subplot(gs[1])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_color("#94A3B8")
    ax2.tick_params(axis="x", direction="out", length=3.5, width=0.8, colors="#4B5563")
    ax2.tick_params(axis="y", length=0)

    mc = data["mc_2027"]
    # Order bottom-to-top from worst to best so progression climbs naturally upward
    order_idx = [0, 2, 1, 3, 4]  # 동시이탈 -> 원태인만 -> 구자욱만 -> 이탈+분산대체 -> 동시잔류
    row_labels = [
        "둘 다 이탈\n(무보강)",
        "원태인만 잔류\n(+4.6 xWAR)",
        "구자욱만 잔류\n(+4.6 xWAR)",
        "이탈 + 분산대체\n(+7.8 WAR)",
        "둘 다 잔류\n(기준선)",
    ]
    row_colors = [BRICK, NAVY, NAVY, BLUE, "#475569"]

    sigma = data["win_model"]["rmse"]  # 4.22W
    cutoff = 73.5
    xgrid = np.linspace(57, 94, 400)
    scale = 9.0  # ridge vertical height scaling

    for row_i, (mc_i, lbl, col) in enumerate(zip(order_idx, row_labels, row_colors)):
        r = mc[mc_i]
        y_base = row_i * 1.15
        pdf = norm.pdf(xgrid, loc=r["mean_w"], scale=sigma) * scale

        # Baseline hairline
        ax2.plot([58, 93], [y_base, y_base], color="#E2E8F0", lw=0.8, zorder=1)
        # Shade < 73.5W (Miss Playoffs) in light grey, >= 73.5W (Make Playoffs) in scenario color
        mask_out = xgrid <= cutoff
        mask_in = xgrid >= cutoff
        ax2.fill_between(xgrid[mask_out], y_base, y_base + pdf[mask_out], color="#E2E8F0", alpha=0.85, zorder=2)
        ax2.fill_between(xgrid[mask_in], y_base, y_base + pdf[mask_in], color=col, alpha=0.35 if mc_i not in (0, 3) else 0.48, zorder=2)
        ax2.plot(xgrid, y_base + pdf, color=col, lw=1.6, zorder=3)
        # Mean win marker on baseline
        ax2.scatter([r["mean_w"]], [y_base + 0.03], s=32, color=col, edgecolors="#FFFFFF", linewidths=0.8, zorder=5)

        # Clean right-hand numeric summary
        ax2.text(93.8, y_base + 0.28, f"{r['mean_w']:.1f}승  (5강 {r['po_prob']:.1f}%)",
                 ha="left", va="center", fontsize=8.4,
                 fontweight="bold" if mc_i in (0, 3, 4) else "normal", color=col)

    # Playoff cutoff dashed line slicing cleanly through all 5 ridges
    ax2.axvline(cutoff, color=BRICK, ls="--", lw=1.25, zorder=6)
    ax2.text(cutoff - 0.5, 5.65, "5강 커트라인 (73.5승)", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=BRICK)

    ax2.set_yticks([i * 1.15 + 0.25 for i in range(5)])
    ax2.set_yticklabels(row_labels, fontsize=8.5)
    for idx_lbl, lbl_obj in enumerate(ax2.get_yticklabels()):
        if idx_lbl in (0, 3):
            lbl_obj.set_fontweight("bold")
            lbl_obj.set_color(BRICK if idx_lbl == 0 else BLUE)
    ax2.set_xlim(58, 105.5)
    ax2.set_xticks([60, 65, 70, 75, 80, 85, 90])
    ax2.set_xticklabels([f"{w}승" for w in [60, 65, 70, 75, 80, 85, 90]])
    ax2.set_ylim(-0.15, 5.95)
    ax2.set_xlabel("2027 시뮬레이션 예상 승수 (색칠 영역 = 5강 진출 확률)", fontsize=8.6, color=SLATE)
    ax2.set_title("(b) 2027 시나리오별 10,000회 몬테카를로 승수 분포", loc="left", fontsize=10.5, fontweight="bold", pad=10)

    fig.suptitle("뎁스 버퍼와 2027년 1만 회 몬테카를로 시뮬레이션",
                 x=0.06, y=1.045, ha="left", fontsize=13.4, fontweight="bold", color="#111827")
    fig.text(0.06, 0.975, "원태인 제외 토종 투수 WAR(0.9→14.2)과 야수 뎁스(-0.3→+4.6) 성장 덕분에, 분산 대체(+7.8 WAR) 시 78.7승(5강 85.8%)까지 복원된다.",
             ha="left", fontsize=9.0, color=SLATE)
    fig.text(0.06, -0.025, "모형: 2023–2026 KBO 40개 팀-시즌 승수 회귀(R²=0.832, RMSE=4.22승). 분산 대체 = 이재현(+1.8)+김영웅(+1.2)+라팍 면역 선발(+2.5)+원정 외야(+2.3).",
             ha="left", fontsize=7.9, color="#94A3B8")
    save_fig(fig, "fig4_front_office_decision_and_2027_mc")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("All 4 authentic Matplotlib R&D charts generated!")
