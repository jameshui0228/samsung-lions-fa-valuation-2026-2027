#!/usr/bin/env python3
"""
Standalone verification & summary demo for the Samsung Lions FA Valuation study (2023-2026 KBO).
Reads outputs/data/samsung_fa_valuation_verified.json with zero proprietary raw-data dependencies
and prints all key headline tables (Surface vs. xStats, PCA Uniqueness, ABS Elevator, 2027 MC).
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "outputs" / "data" / "samsung_fa_valuation_verified.json"


def main() -> None:
    d = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    wt = d["won_taein"]
    gu = d["gu_jawook"]

    print("=" * 78)
    print("SAMSUNG LIONS FA VALUATION & 2027 MONTE CARLO — VERIFIED SUMMARY")
    print("=" * 78)
    print(f"Scope: 2023-2026 KBO Regular Season | 882,837 3D Pitches | 226,819 PAs")
    print()

    print("[1] MIRROR-IMAGE MARKET MISPRICING (2026)")
    wt26 = [s for s in wt["seasons"] if s["year"] == 2026][0]
    gu26 = [s for s in gu["seasons"] if s["year"] == 2026][0]
    print(f"  Won Tae-in : Surface ERA {wt26['ERA']:.2f} (BABIP .{int(round(wt26['babip']*1000)):03d} #{wt['babip_2026_rank']}/{wt['n_starters_2026']}) "
          f"-> xERA {wt26['xERA']:.2f} / FIP {wt26['FIP']:.2f} | WAR {wt26['WAR']:.2f} -> xWAR {wt['xwar_2026']:.2f} -> 2027 {wt['proj_2027_xwar']:.2f}")
    print(f"  Gu Ja-wook : Surface wOBA .{int(round(gu26['woba']*1000)):03d} (BABIP .{int(round(gu26['babip']*1000)):03d} #{gu['babip_2026_rank']}/{gu['n_batters_2026']}) "
          f"-> xwOBA .{int(round(gu26['xwOBA']*1000)):03d} | WAR {gu26['WAR']:.2f} -> xWAR {gu['xwar_2026']:.2f} -> 2027 {gu['proj_2027_xwar']:.2f}")
    print()

    print("[2] HIGH-DIMENSIONAL SKILL EMBEDDINGS & NEAREST CLONES (2024-2026, FULL-SPACE 3-NN)")
    pb, ps = d["pca_batters"], d["pca_starters"]
    print(f"  Gu Ja-wook ({pb['dims']}D Skill Batters, N={gu['n_batters_embed']}, 2D PCA {sum(pb['var_exp'][:2]):.1f}%, r={pb['dist_r']:.2f}): "
          f"Rank #{gu['batter_uniqueness_rank']} (Top {gu['batter_uniqueness_rank']/gu['n_batters_embed']*100:.1f}%), 3-NN={gu['nn3_dist']:.2f} vs med {gu['med_nn3_dist']:.2f}")
    print("    Top 5 Clones:", ", ".join(f"{c['name']}({c['dist']:.2f})" for c in gu["clones"][:5]))
    print(f"  Won Tae-in ({ps['dims']}D Pitching Skill Starters, N={wt['n_starters_embed']}, 2D PCA 69.9%, r={ps['dist_r']:.2f}): "
          f"Rank #{wt['starter_uniqueness_rank']}, 3-NN={wt['nn3_dist']:.2f} vs med {wt['med_nn3_dist']:.2f} | Tunneling {wt['tunnel_cm']:.2f}cm (#4 KBO)")
    print("    Top 7 Clones:", ", ".join(f"{c['name']}({c['dist']:.2f})" for c in wt["clones"][:7]))
    print()

    print("[3] HIDDEN EXTERNALITIES (ABS ELEVATOR LEAGUE PROOF & CONTROLLED ABSENCE OLS)")
    lp = d["abs_elevator"]["league_p12"]
    print(f"  KBO Pitches 1-2 (+10cm vs flat vs -10cm): TooLow {lp['up_10cm']['too_low_pct']:.2f}% vs {lp['flat_3cm']['too_low_pct']:.2f}% vs {lp['down_10cm']['too_low_pct']:.2f}% (p={lp['p_low']:.5f}) | Ball% p={lp['p_ball']:.5f}")
    top3 = d["abs_elevator"]["team_jumps"][:3]
    print("  Consecutive |Δsz_top| >= 12cm:", " | ".join(f"{t['team']} {t['pct_12cm']:.2f}%" for t in top3))
    ols = d["controlled_absence_ols"]
    print(f"  Gu Ja-wook Presence OLS (430G): RS {ols['gu_rs']['coef']:+.3f}/G (p={ols['gu_rs']['p']:.4f}) | "
          f"Win% {ols['gu_win']['coef']*100:+.1f}%p (p={ols['gu_win']['p']:.4f})")
    print()

    print("[4] 2027 10,000-RUN MONTE CARLO SCENARIOS (R²=0.832, RMSE=4.22W)")
    print(f"  {'Scenario':<30} {'DomWAR':>7} {'Mean W':>7} {'P10-P90':>11} {'Top-5%':>8} {'Top-2%':>8}")
    for s in d["mc_2027"]:
        print(f"  {s['key']:<30} {s['dom_war']:>7.1f} {s['mean_w']:>7.1f} {s['p10_w']:>5.1f}-{s['p90_w']:<5.1f} {s['po_prob']:>7.1f}% {s['top2_prob']:>7.1f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()
