"""Capture a real /recommend call and render an honest, shareable flow GIF.

Live mode requires the already-running local Docker API and serving bundles.
Replay mode creates a preview from an explicitly labeled recorded response.
User identifiers never appear in the public GIF or sanitized summary.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DATASETS = ("movielens-1m", "retailrocket", "amazon-video-games")
METHODS = ("rrf", "logistic", "lightgbm_classifier", "lambdamart")


def request_recommend(base_url: str, dataset: str, model: str, user_id: str,
                      top_k: int, *, timeout: int = 30) -> dict:
    """Send a normal authenticated HTTP request and validate the returned schema."""
    url = base_url.rstrip("/") + "/recommend"
    payload = json.dumps({"dataset": dataset, "user_id": user_id,
                          "model": model, "top_k": top_k}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    key = os.getenv("RECSYS_API_KEY", "")
    if key:
        headers["X-API-Key"] = key
    request = Request(url, data=payload, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            document = json.load(response)
    except (HTTPError, URLError) as exc:
        raise RuntimeError(f"Serving request failed: {exc}") from exc
    if not isinstance(document.get("recommendations"), list):
        raise ValueError("Unexpected response: recommendations must be a list")
    if document.get("dataset") != dataset or document.get("model") != model:
        raise ValueError("Response dataset or model differs from the request")
    if not document["recommendations"]:
        raise ValueError("No recommendations returned; nothing to demonstrate")
    if len({row["item_id"] for row in document["recommendations"]}) != len(document["recommendations"]):
        raise ValueError("Duplicate items in the served recommendations")
    return document


def known_user_candidates(root: Path, dataset: str, limit: int = 50) -> list[str]:
    """Read candidate profile IDs privately, exclusively from the training snapshot."""
    file = root / "artifacts" / "serving" / dataset / "snapshot.sqlite"
    if not file.is_file():
        raise FileNotFoundError(
            f"Missing serving snapshot: {file}. Generate serving bundles first."
        )
    with sqlite3.connect(f"file:{file.resolve()}?mode=ro", uri=True) as con:
        rows = con.execute(
            """SELECT user_id FROM user_items GROUP BY user_id
               HAVING SUM(positive) >= 5
               ORDER BY SUM(positive) DESC, user_id LIMIT ?""",
            [limit],
        ).fetchall()
    if not rows:
        raise ValueError("No historical profiles with five positive interactions")
    return [str(row[0]) for row in rows]


def public_summary(response: dict, *, mode: str, provenance: str) -> dict:
    """Keep evidence useful but exclude user IDs and raw interaction histories."""
    rows = response["recommendations"]
    return {
        "dataset": str(response["dataset"]),
        "method": str(response["model"]),
        "score_type": str(response.get("score_type", "ranking_score")),
        "top_k": int(response.get("top_k", len(rows))),
        "candidate_count": int(response.get("candidate_count", 0)),
        "user_mode": mode,
        "user_known": bool(response.get("user_known", False)),
        "known_collaborative_seeds": int(response.get("known_collaborative_seeds", 0)),
        "fallback_reason": response.get("fallback_reason"),
        "cutoff_utc": response.get("cutoff_utc"),
        "recommendations": [
            {"rank": int(r["rank"]), "item_id": str(r["item_id"]),
             "score": float(r["score"]),
             "retrieval_rank": int(r.get("retrieval_rank", r["rank"])),
             "sources": list(r.get("sources", []))}
            for r in rows[:5]
        ],
        "provenance": provenance,
        "capture_utc": datetime.now(timezone.utc).isoformat() if provenance == "live_http" else None,
        "privacy_note": "User identifiers and raw histories intentionally omitted",
    }


def _font(size: int, *, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "DejaVuSans-Bold.ttf"] if bold else
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, ValueError):
            pass
    return ImageFont.load_default()


def render_flow_gif(summary: dict, dest: Path) -> Path:
    """Animate request -> retrieval -> ranking -> response with actual returned values."""
    from PIL import Image, ImageDraw

    w, h = 1080, 560
    bg = "#0B1421"
    panel = "#152437"
    border = "#2C4058"
    text = "#EAF2FA"
    muted = "#A3B4C8"
    accent = "#40C9B5"
    gold = "#FFCA73"
    title_font = _font(30, bold=True)
    header_font = _font(18, bold=True)
    body_font = _font(21)
    mono_font = _font(17)
    small_font = _font(16)
    steps = ["REQUEST", "RETRIEVAL", "RANKING", "RESPONSE"]
    dataset = summary["dataset"]
    method = summary["method"]
    labels = {
        "rrf": "Reciprocal Rank Fusion",
        "logistic": "Logistic Regression",
        "lightgbm_classifier": "LightGBM Classifier",
        "lambdamart": "LambdaMART",
    }
    items = summary["recommendations"]
    if not items:
        raise ValueError("Cannot animate an empty recommendation response")

    def draw_frame(current: int):
        image = Image.new("RGB", (w, h), bg)
        d = ImageDraw.Draw(image)
        d.text((53, 30), "TWO-STAGE RECOMMENDER  /  MODEL SERVING", font=header_font, fill=gold)
        d.text((53, 66), "One request. Real retrieval. Ranked response.",
               font=title_font, fill=text)
        for i, step in enumerate(steps):
            x = 54 + i * 252
            d.rounded_rectangle((x, 128, x + 225, 167), radius=10,
                                fill=accent if i == current else panel,
                                outline=accent if i == current else border, width=2)
            d.text((x + 15, 137), f"0{i+1}   {step}", font=small_font,
                   fill=bg if i == current else muted)
        d.rounded_rectangle((53, 190, 1027, 495), radius=18,
                            fill=panel, outline=border, width=2)
        left = 87
        d.text((left, 219), steps[current] + "   /   " + dataset, font=header_font, fill=accent)
        if current == 0:
            lines = [
                "POST  /recommend",
                f"dataset    = {dataset}",
                f"model      = {method}",
                f"top_k      = {summary['top_k']}",
                f"profile    = {'known historical user' if summary['user_known'] else 'unknown at training cutoff'}",
            ]
            for j, line in enumerate(lines):
                d.text((left, 263 + j*38), line, font=body_font if j == 0 else mono_font,
                       fill=text if j == 0 else muted)
        elif current == 1:
            texts = [
                "Popularity  +  Item-Item kNN  ->  RRF candidates",
                f"retrieved candidates: {summary['candidate_count']}",
                f"collaborative seeds:  {summary['known_collaborative_seeds']}",
                ("fallback: " + str(summary['fallback_reason']))
                if summary.get("fallback_reason") else "personalized history available",
                "Shown items are from the returned Top-K, not the full pool.",
            ]
            for j, line in enumerate(texts):
                d.text((left, 270 + j*38), line, font=mono_font,
                       fill=text if j == 0 else muted)
        elif current == 2:
            d.text((left, 263), f"Scoring method: {labels.get(method, method)}",
                   font=body_font, fill=text)
            d.text((left, 310), f"Score type: {summary['score_type']}",
                   font=mono_font, fill=muted)
            for j, row in enumerate(items[:3]):
                d.text((left, 356 + j*35),
                       f"#{row['rank']}  item {row['item_id'][:28]}    score {row['score']:.6f}",
                       font=mono_font, fill=text)
        else:
            d.text((left, 251), f"HTTP 200  |  {len(items)} Top-K items displayed",
                   font=body_font, fill=text)
            for j, row in enumerate(items[:5]):
                src = ", ".join(str(s) for s in row.get("sources", []))
                line = (f"{row['rank']:>2}.  {row['item_id'][:24]:<24} "
                        f"{row['score']:.4f}    {src[:25]}")
                d.text((left, 300 + j*34), line, font=mono_font, fill=muted)
        footer = ("LIVE HTTP CAPTURE" if summary["provenance"] == "live_http"
                  else "RECORDED RESPONSE REPLAY - regenerate from the live API")
        d.text((53, 523), footer, font=small_font, fill=gold)
        d.text((1025, 523), "Frozen history / no held-out labels", font=small_font,
               fill=muted, anchor="ra")
        return image

    dest.parent.mkdir(parents=True, exist_ok=True)
    frames = [draw_frame(i) for i in range(4)]
    frames[0].save(dest, save_all=True, append_images=frames[1:],
                   duration=[1900, 2250, 2350, 3050], loop=0,
                   optimize=True, disposal=2)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", choices=DATASETS, default="amazon-video-games")
    parser.add_argument("--model", choices=METHODS, default="logistic")
    parser.add_argument("--user-mode", choices=("known", "unknown"), default="known")
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--from-json", type=Path, default=None,
                        help="Replay a recorded, sanitized summary without calling the API")
    parser.add_argument("--gif", type=Path, default=Path("docs/assets/serving-flow.gif"))
    parser.add_argument("--json", type=Path, default=Path("demo/output/response.json"))
    args = parser.parse_args()
    if not 1 <= args.top_k <= 50:
        parser.error("top_k must be 1..50 for a compact demonstration")

    if args.from_json:
        summary = json.loads(args.from_json.read_text(encoding="utf-8"))
        summary["provenance"] = "recorded_replay"
    else:
        user_ids = (
            known_user_candidates(args.project_root.resolve(), args.dataset)
            if args.user_mode == "known" else ["__portfolio_demo_unknown_user__"]
        )
        response = None
        for user_id in user_ids:
            candidate = request_recommend(args.url, args.dataset, args.model,
                                          user_id, args.top_k)
            if args.user_mode != "known" or (
                candidate["user_known"]
                and candidate["known_collaborative_seeds"] > 0
            ):
                response = candidate
                break
        if response is None:
            raise RuntimeError("No known historical user with collaborative seeds; "
                               "try --user-mode unknown or another dataset")
        summary = public_summary(response, mode=args.user_mode, provenance="live_http")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    render_flow_gif(summary, args.gif)
    print("GIF:       ", args.gif)
    print("Private log:", args.json, "(no user identifiers)")
    print("Evidence:  ", summary["provenance"])
    print("Dataset:   ", summary["dataset"], "| method:", summary["method"])
    print("Candidates:", summary["candidate_count"],
          "| collaborative seeds:", summary["known_collaborative_seeds"])
    print("Top item:  ", summary["recommendations"][0]["item_id"])


if __name__ == "__main__":
    main()
