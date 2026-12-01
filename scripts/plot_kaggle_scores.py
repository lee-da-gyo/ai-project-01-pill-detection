"""Kaggle 제출 기록(reports/kaggle_submissions.csv)으로 public · private 점수 추이 그림을 만든다.

사용법
    python scripts/plot_kaggle_scores.py    # → reports/figures/24_kaggle_scores.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR / "src"))
from pilldet.viz import setup_korean_font  # noqa: E402

SHOWN = [  # 학습 데이터를 늘려 간 순서와 마감 후 비교 · 진단 (파일 이름, 축 이름)
    ("final_yolo11s_single.csv", "대회 데이터만\nYOLO11s · 56종"),
    ("a0_aihub_pilot_11s.csv", "+ AI Hub 1묶음\nYOLO11s · 76종"),
    ("final_yolo11s_aihub.csv", "+ AI Hub 전체\nYOLO11s · 118종\n(최종 선택)"),
    ("final_11s_11m_wbf_aihub.csv", "+ AI Hub 전체\n11s + 11m WBF\n(마감 후)"),
    ("진단1_56종만.csv", "진단: 최종 선택에서\n기존 56종만 남김\n(마감 후)"),
]
COLORS = {"public": "#2a78d6", "private": "#eb6834"}  # 검증한 2색 (색각 이상 시뮬레이션 ΔE 24.7)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    setup_korean_font()
    sub = pd.read_csv(REPO_DIR / "reports" / "kaggle_submissions.csv").set_index("file")
    rows = sub.loc[[f for f, _ in SHOWN]]
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    w = 0.36
    for k, (col, label) in enumerate([("public", "public (테스트 약 50%)"), ("private", "private (나머지 50%, 최종 순위)")]):
        xs = [i + (k - 0.5) * (w + 0.02) for i in range(len(rows))]
        bars = ax.bar(xs, rows[col], width=w, color=COLORS[col], label=label, edgecolor="#fcfcfb", linewidth=1)
        for b, v in zip(bars, rows[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(rows)), [name for _, name in SHOWN], fontsize=8.5, color=INK)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Kaggle mAP@[0.75:0.95]", color=MUTED, fontsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", colors=MUTED, labelsize=8, length=0)
    ax.tick_params(axis="x", length=0)
    ax.axvline(2.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.text(2.58, 0.77, "마감 후 제출 →", fontsize=8, color=MUTED, va="top")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK)
    ax.set_title("Kaggle 점수: 학습 데이터 확장과 마감 후 비교", fontsize=11, color=INK, loc="left", pad=12)
    fig.tight_layout()
    out = REPO_DIR / "reports" / "figures" / "24_kaggle_scores.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    print(out)


if __name__ == "__main__":
    main()
