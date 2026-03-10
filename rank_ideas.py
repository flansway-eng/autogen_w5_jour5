import re
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

IDEAS_DIR = Path("ideas")

@dataclass
class IdeaScore:
    file: str
    score: int
    title: str
    reasons: List[str]

def read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")

def count_occurrences(text: str, patterns: List[str]) -> int:
    t = text.lower()
    return sum(1 for pat in patterns if pat in t)

def extract_concept_name(text: str) -> str:
    # tente de récupérer "Nom du concept" (V1 ou V2/V3)
    m = re.search(r"Nom du concept\**\s*\)?\s*(.+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()[:80]
    # fallback: 1ère ligne non vide
    for line in text.splitlines():
        if line.strip() and not line.strip().startswith("#"):
            return line.strip()[:80]
    return "Concept"

def score_one(text: str) -> Tuple[int, List[str]]:
    reasons: List[str] = []
    score = 0
    t = text.lower()

    # 1) Structure 1..7 (jusqu’à 14 points)
    sections = ["1)", "2)", "3)", "4)", "5)", "6)", "7)"]
    sec_count = sum(1 for s in sections if s in t)
    score += sec_count * 2
    reasons.append(f"Structure 1..7: {sec_count}/7")

    # 2) MVP clair (3 features)
    if "mvp" in t and ("3 features" in t or "3 fonctionnalités" in t or "feature" in t):
        score += 6
        reasons.append("MVP: présent et orienté features")
    elif "mvp" in t:
        score += 3
        reasons.append("MVP: présent")

    # 3) Business model concret (pricing, commission, abonnement)
    bm_hits = count_occurrences(t, ["abonnement", "commission", "forfait", "prix", "€/mois", "%", "tarif", "escrow"])
    score += min(10, bm_hits * 2)
    reasons.append(f"Business model signaux: {bm_hits}")

    # 4) Risque + mitigation
    if "risque" in t and ("mitigation" in t or "réduction" in t or "atténuation" in t):
        score += 6
        reasons.append("Risque+mitigation: présent")
    elif "risque" in t:
        score += 3
        reasons.append("Risque: présent")

    # 5) Spécificité locale (Afrique francophone)
    local_hits = count_occurrences(t, ["afrique", "côte d’ivoire", "cote d'ivoire", "sénégal", "benin", "cameroun", "abidjan"])
    score += min(8, local_hits * 2)
    reasons.append(f"Ancrage local signaux: {local_hits}")

    # 6) Itérations (V2/V3)
    if "idée v2" in t:
        score += 3
        reasons.append("Itération: V2")
    if "idée v3" in t:
        score += 3
        reasons.append("Itération: V3")

    return score, reasons

def main() -> None:
    files = sorted(IDEAS_DIR.glob("idea_*.md"))
    if not files:
        print("Aucun fichier ideas/idea_*.md trouvé.")
        return

    scored: List[IdeaScore] = []
    for f in files:
        text = read_text(f)
        concept = extract_concept_name(text)
        score, reasons = score_one(text)
        scored.append(IdeaScore(file=f.name, score=score, title=concept, reasons=reasons))

    scored.sort(key=lambda x: x.score, reverse=True)

    print("=== TOP 3 IDEAS (deterministic) ===")
    for i, it in enumerate(scored[:3], start=1):
        print(f"\n#{i}  {it.file}  | score={it.score}")
        print(f"Concept: {it.title}")
        for r in it.reasons:
            print(f"- {r}")

    print("\n=== FULL RANKING ===")
    for it in scored:
        print(f"{it.file}\t{it.score}\t{it.title}")

if __name__ == "__main__":
    main()
