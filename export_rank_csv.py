import csv
import re
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

IDEAS_DIR = Path("ideas")
OUT = Path("ideas_ranking.csv")

@dataclass
class IdeaRow:
    file: str
    score: int
    concept: str
    structure_1_7: int
    mvp_score: int
    bm_signals: int
    risk_mitigation: int
    local_signals: int
    has_v2: int
    has_v3: int

def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")

def extract_concept_name(text: str) -> str:
    m = re.search(r"Nom du concept\**\s*\)?\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()[:120]
    for line in text.splitlines():
        if line.strip() and not line.strip().startswith("#"):
            return line.strip()[:120]
    return "Concept"

def count_occurrences(t: str, patterns: List[str]) -> int:
    return sum(1 for pat in patterns if pat in t)

def score_components(text: str) -> Tuple[int, dict]:
    t = text.lower()
    sections = ["1)", "2)", "3)", "4)", "5)", "6)", "7)"]
    sec_count = sum(1 for s in sections if s in t)

    mvp_score = 0
    if "mvp" in t and ("3 features" in t or "3 fonctionnalités" in t or "feature" in t):
        mvp_score = 2
    elif "mvp" in t:
        mvp_score = 1

    bm_hits = count_occurrences(t, ["abonnement", "commission", "forfait", "prix", "€/mois", "%", "tarif", "escrow"])
    risk_mit = 0
    if "risque" in t and ("mitigation" in t or "atténuation" in t or "reduction" in t or "réduction" in t):
        risk_mit = 2
    elif "risque" in t:
        risk_mit = 1

    local_hits = count_occurrences(t, ["afrique", "côte d’ivoire", "cote d'ivoire", "sénégal", "benin", "cameroun", "abidjan"])
    has_v2 = 1 if "idée v2" in t else 0
    has_v3 = 1 if "idée v3" in t else 0

    # Score global aligné avec rank_ideas.py
    score = 0
    score += sec_count * 2
    score += 6 if mvp_score == 2 else (3 if mvp_score == 1 else 0)
    score += min(10, bm_hits * 2)
    score += 6 if risk_mit == 2 else (3 if risk_mit == 1 else 0)
    score += min(8, local_hits * 2)
    score += 3 if has_v2 else 0
    score += 3 if has_v3 else 0

    return score, {
        "sec_count": sec_count,
        "mvp_score": mvp_score,
        "bm_hits": bm_hits,
        "risk_mit": risk_mit,
        "local_hits": local_hits,
        "has_v2": has_v2,
        "has_v3": has_v3,
    }

def main() -> None:
    files = sorted(IDEAS_DIR.glob("idea_*.md"))
    if not files:
        print("Aucun fichier ideas/idea_*.md trouvé.")
        return

    rows: List[IdeaRow] = []
    for f in files:
        text = read_text(f)
        concept = extract_concept_name(text)
        score, comp = score_components(text)

        rows.append(IdeaRow(
            file=f.name,
            score=score,
            concept=concept,
            structure_1_7=comp["sec_count"],
            mvp_score=comp["mvp_score"],
            bm_signals=comp["bm_hits"],
            risk_mitigation=comp["risk_mit"],
            local_signals=comp["local_hits"],
            has_v2=comp["has_v2"],
            has_v3=comp["has_v3"],
        ))

    rows.sort(key=lambda r: r.score, reverse=True)

    with OUT.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow([c.name for c in IdeaRow.__dataclass_fields__.values()])
        for r in rows:
            w.writerow([
                r.file, r.score, r.concept, r.structure_1_7, r.mvp_score,
                r.bm_signals, r.risk_mitigation, r.local_signals, r.has_v2, r.has_v3
            ])

    print(f"OK: export CSV -> {OUT} ({len(rows)} lignes)")

if __name__ == "__main__":
    main()
