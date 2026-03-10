import os
import re
import json
import asyncio
import importlib.util
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent

import agent_template


BASE_DIR = Path(__file__).parent
GEN_DIR = BASE_DIR / "generated"
IDEA_DIR = BASE_DIR / "ideas"
REGISTRY_PATH = BASE_DIR / "registry.json"

N_AGENTS = int(os.getenv("DAY5_N_AGENTS", "5"))
DRY_RUN = os.getenv("DAY5_DRY_RUN", "0").strip() == "1"
RELAY_PROB = float(os.getenv("DAY5_RELAY_PROB", "0.35"))
RANDOM_SEED = int(os.getenv("DAY5_SEED", "42"))

# Vocabulaire tags contrôlé (évite tags “fantaisie”)
ALLOWED_TAGS = {
    "agri", "logistique", "sante", "education", "fintech", "energie",
    "commerce", "rh", "tourisme", "immobilier", "industrie", "ia", "data"
}


@dataclass
class AgentSpec:
    idx: int
    name: str
    system_message: str
    tags: List[str]


def sanitize_filename(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]+", "_", s)


def normalize_tags(tags: List[str]) -> List[str]:
    out = []
    for t in tags:
        t = str(t).strip().lower()
        if t in ALLOWED_TAGS and t not in out:
            out.append(t)
    return out[:5]


def build_agent_module_code(spec: AgentSpec) -> str:
    safe_prompt = spec.system_message.replace('"""', "''")
    return f'''"""
AUTO-GENERATED AGENT MODULE
name: {spec.name}
tags: {", ".join(spec.tags)}
"""

from agent_template import make_agent

def build():
    return make_agent(
        name="{spec.name}",
        system_message="""{safe_prompt}""",
    )
'''


def dynamic_import(module_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {module_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore
    return mod


def build_task_prompt_v1() -> str:
    # On verrouille le contexte “Afrique francophone” pour éviter les dérives
    return (
        "Contexte obligatoire: Afrique francophone (ex: Côte d’Ivoire, Sénégal, Bénin, Cameroun...).\n"
        "Donne 1 idée business.\n"
        "Format:\n"
        "1) Nom du concept\n"
        "2) Problème\n"
        "3) Solution\n"
        "4) Cible\n"
        "5) MVP (3 features)\n"
        "6) Business model\n"
        "7) 1 risque + mitigation\n"
        "Réponse en français."
    )


def build_task_prompt_refine(v1: str) -> str:
    return (
        "Tu es un agent d'amélioration d'idées business.\n"
        "Contexte obligatoire: Afrique francophone. Ne cite pas de villes/pays hors Afrique.\n"
        "Améliore l'idée ci-dessous : rends-la plus concrète, améliore le MVP, clarifie le modèle économique.\n"
        "Contraintes:\n"
        "- Garde le même format (1..7)\n"
        "- Sois plus précis (cible, pricing, MVP)\n"
        "- 10 à 18 lignes\n\n"
        f"IDÉE V1:\n{v1}\n"
    )


async def run_agent(agent: AssistantAgent, task: str) -> str:
    r = await agent.run(task=task)
    text = ""
    for m in reversed(r.messages):
        if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
            c = getattr(m, "content", "")
            if isinstance(c, str) and c.strip():
                text = c.strip()
                break
    return text or "(no text)"


# ---------- CREATOR: génère prompts + tags (JSON) ----------
async def generate_specs(creator: AssistantAgent, n: int) -> List[Dict]:
    prompt = (
        "Génère une liste de profils d'agents pour produire des idées business.\n"
        f"Retourne exactement {n} objets JSON.\n"
        "Chaque objet doit avoir:\n"
        "- system_prompt: string (français, 2 à 4 lignes)\n"
        "- tags: array de 2 à 4 tags parmi cette liste uniquement:\n"
        f"{sorted(ALLOWED_TAGS)}\n"
        "Format de sortie: JSON array d'objets. Rien d'autre.\n"
    )
    r = await creator.run(task=prompt)

    text = ""
    for m in reversed(r.messages):
        if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
            c = getattr(m, "content", "")
            if isinstance(c, str) and c.strip():
                text = c.strip()
                break

    try:
        arr = json.loads(text)
        if isinstance(arr, list) and len(arr) == n:
            ok = True
            for it in arr:
                if not isinstance(it, dict):
                    ok = False
                if "system_prompt" not in it or "tags" not in it:
                    ok = False
            if ok:
                return arr
    except Exception:
        pass

    # Fallback déterministe si JSON invalide
    fallback = [
        {"system_prompt": "Tu es un agent agri/logistique. Propose une idée rentable pour connecter producteurs et marchés en Afrique francophone.", "tags": ["agri", "logistique"]},
        {"system_prompt": "Tu es un agent santé. Propose une idée e-santé simple (MVP + pricing) pour Afrique francophone.", "tags": ["sante", "data"]},
        {"system_prompt": "Tu es un agent éducation. Propose une idée edtech (MVP + acquisition) pour Afrique francophone.", "tags": ["education", "ia"]},
        {"system_prompt": "Tu es un agent fintech. Propose une idée fintech conforme (MVP + go-to-market) pour Afrique francophone.", "tags": ["fintech", "commerce"]},
        {"system_prompt": "Tu es un agent énergie/industrie. Propose une idée pour optimiser coûts énergie en PME Afrique francophone.", "tags": ["energie", "industrie"]},
    ]
    return fallback[:n]


# ---------- Choix “intelligent” du refiner ----------
def score_refiner(tags: List[str], idea_v1: str) -> int:
    """
    Scoring déterministe:
    +2 si tag apparaît dans le texte
    +1 si tag est implicitement lié (petite table)
    """
    t = (idea_v1 or "").lower()
    implicit = {
        "agri": ["agri", "agric", "producteur", "récolte", "ferme", "maraîch"],
        "logistique": ["logist", "livraison", "transport", "trajet", "camion", "fret"],
        "sante": ["sant", "clinique", "patient", "médec", "pharma"],
        "education": ["école", "cours", "apprenant", "formation", "edtech"],
        "fintech": ["paiement", "wallet", "crédit", "banque", "financ"],
        "commerce": ["marché", "vente", "boutique", "client", "commande"],
        "ia": ["ia", "agent", "llm", "copilot", "automatisation"],
        "data": ["donnée", "analytics", "tableau", "kpi", "dashboard"],
        "energie": ["énergie", "solaire", "électricité", "carburant"],
        "industrie": ["usine", "maintenance", "production"],
        "rh": ["recrut", "talent", "emploi"],
        "tourisme": ["tourisme", "hôtel", "voyage"],
        "immobilier": ["immobilier", "logement", "location"],
    }

    s = 0
    for tag in tags:
        if tag in t:
            s += 2
        for kw in implicit.get(tag, []):
            if kw in t:
                s += 1
                break
    return s


def pick_refiner(me: str, specs: List[AgentSpec], idea_v1: str) -> str:
    """
    Retourne le nom de l'agent refiner le plus pertinent (≠ me).
    Tie-break: idx plus petit.
    """
    candidates = [sp for sp in specs if sp.name != me]
    scored = []
    for sp in candidates:
        scored.append((score_refiner(sp.tags, idea_v1), sp.idx, sp.name))
    scored.sort(reverse=True)  # score desc, idx desc -> on corrige idx en second critère ci-dessous

    # tri stable: score desc, idx asc
    scored = sorted(scored, key=lambda x: (-x[0], x[1]))

    return scored[0][2] if scored else me


async def run_one(spec: AgentSpec, specs: List[AgentSpec], agents: Dict[str, AssistantAgent], rng: random.Random) -> Tuple[int, str, str, str, str]:
    """
    Retourne (idx, agent_name, idea_v1, refiner_name_or_empty, idea_v2_or_empty)
    """
    agent = agents[spec.name]
    idea_v1 = await run_agent(agent, build_task_prompt_v1())

    idea_v2 = ""
    refiner = ""
    if rng.random() < RELAY_PROB and len(agents) > 1:
        refiner = pick_refiner(spec.name, specs, idea_v1)
        if refiner != spec.name:
            relay_agent = agents[refiner]
            idea_v2 = await run_agent(relay_agent, build_task_prompt_refine(idea_v1))

    return spec.idx, spec.name, idea_v1, refiner, idea_v2


async def main() -> None:
    load_dotenv(override=True)
    rng = random.Random(RANDOM_SEED)

    GEN_DIR.mkdir(exist_ok=True)
    IDEA_DIR.mkdir(exist_ok=True)

    creator = agent_template.make_agent(
        name="creator",
        system_message="Tu es un architecte d'agents. Tu produis des system prompts + tags, pas de code.",
    )

    raw_specs = await generate_specs(creator, N_AGENTS)

    specs: List[AgentSpec] = []
    for i, it in enumerate(raw_specs, start=1):
        sp = str(it.get("system_prompt", "")).strip()
        tags = normalize_tags(it.get("tags", []))
        if not tags:
            tags = ["commerce"]
        specs.append(AgentSpec(idx=i, name=f"agent_{i:02d}", system_message=sp, tags=tags))

    # Sauver le registry (traçabilité)
    REGISTRY_PATH.write_text(json.dumps([asdict(s) for s in specs], ensure_ascii=False, indent=2), encoding="utf-8")

    # Générer modules contrôlés
    for spec in specs:
        code = build_agent_module_code(spec)
        mod_path = GEN_DIR / f"{sanitize_filename(spec.name)}.py"
        mod_path.write_text(code, encoding="utf-8")

    print(f"[DAY5] generated {len(specs)} agent modules in {GEN_DIR}", flush=True)
    print(f"[DAY5] registry saved: {REGISTRY_PATH}", flush=True)

    if DRY_RUN:
        print("[DAY5] DRY_RUN=1 => generation only (no execution)", flush=True)
        return

    # Import + instanciation
    agents: Dict[str, AssistantAgent] = {}
    for spec in specs:
        mod_path = GEN_DIR / f"{sanitize_filename(spec.name)}.py"
        mod = dynamic_import(mod_path, f"generated_{spec.name}")
        agents[spec.name] = mod.build()

    # Exécution parallèle
    tasks = [run_one(spec, specs, agents, rng) for spec in specs]
    results = await asyncio.gather(*tasks)

    # Sauvegarde
    for idx, name, v1, refiner, v2 in results:
        out = IDEA_DIR / f"idea_{idx:02d}.md"
        content = [f"# {name}\n", f"Tags: {', '.join([s.tags for s in specs if s.name==name][0])}\n\n"]
        content += ["## Idée V1\n", v1.strip() + "\n"]

        content += ["\n---\n"]
        if v2.strip():
            content += [f"## Idée V2 (améliorée)\n", f"_Refiner: {refiner}_\n\n", v2.strip() + "\n"]
        else:
            content += ["## Idée V2\n", "_Pas de rebond (relay non déclenché)._ \n"]

        out.write_text("".join(content), encoding="utf-8")

    print(f"[DAY5] ideas saved in {IDEA_DIR}", flush=True)
    print(f"[DAY5] relay_prob={RELAY_PROB} seed={RANDOM_SEED}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
