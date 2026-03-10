import os
import json
import asyncio
import random
from pathlib import Path
from dataclasses import asdict
from typing import Dict, List, Tuple

from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent

# On réutilise strictement les fonctions déjà validées dans world_day5.py
from world_day5 import (
    AgentSpec,
    GEN_DIR,
    IDEA_DIR,
    REGISTRY_PATH,
    sanitize_filename,
    dynamic_import,
    build_task_prompt_v1,
    build_task_prompt_refine,
    run_agent,
    pick_refiner,
)

ROUNDS = int(os.getenv("DAY5_ROUNDS", "3"))               # nombre de versions max: V1..Vn
RELAY_PROB = float(os.getenv("DAY5_RELAY_PROB", "0.80"))  # probabilité de rebond à chaque tour
SEED = int(os.getenv("DAY5_SEED", "42"))
CONCURRENCY = int(os.getenv("DAY5_CONCURRENCY", "3"))
CALL_TIMEOUT_S = int(os.getenv("DAY5_CALL_TIMEOUT", "90"))

# Garde-fou géographique minimal : on refuse les mentions explicites hors Afrique
BANNED_GEO = ["toulouse", "france", "paris", "london", "new york", "tokyo", "europe"]


def parse_registry() -> List[AgentSpec]:
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    specs: List[AgentSpec] = []
    for it in data:
        specs.append(
            AgentSpec(
                idx=int(it["idx"]),
                name=str(it["name"]),
                system_message=str(it["system_message"]),
                tags=list(it.get("tags", [])),
            )
        )
    return specs


def structure_score(text: str) -> int:
    """Score déterministe: combien de sections 1..7 sont présentes."""
    t = (text or "").lower()
    score = 0
    for k in ["1)", "2)", "3)", "4)", "5)", "6)", "7)"]:
        if k in t:
            score += 1
    return score


def has_banned_geo(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in BANNED_GEO)


async def run_agent_timeout(agent: AssistantAgent, task: str) -> str:
    """Appel LLM avec timeout pour éviter un blocage infini."""
    return await asyncio.wait_for(run_agent(agent, task), timeout=CALL_TIMEOUT_S)


async def refine_once(
    agents: Dict[str, AssistantAgent],
    specs: List[AgentSpec],
    author: str,
    current_text: str,
    rng: random.Random,
) -> Tuple[str, str]:
    """
    Retourne (refiner_name, refined_text) ou ("", "") si pas de rebond.
    """
    if rng.random() >= RELAY_PROB or len(agents) <= 1:
        return "", ""

    refiner = pick_refiner(author, specs, current_text)
    if refiner == author:
        return "", ""

    refined = await run_agent_timeout(agents[refiner], build_task_prompt_refine(current_text))

    # Garde-fou: si géographie hors Afrique, on retente UNE fois avec consigne renforcée
    if has_banned_geo(refined):
        stronger = (
            "IMPORTANT: Supprime toute mention hors Afrique et remplace par un exemple Afrique francophone "
            "(Côte d’Ivoire, Sénégal, Bénin, Cameroun...).\n\n"
            + build_task_prompt_refine(current_text)
        )
        refined2 = await run_agent_timeout(agents[refiner], stronger)
        refined = refined2

    # Qualité minimale: si structure se dégrade fortement, on refuse l'upgrade
    if structure_score(refined) < max(5, structure_score(current_text) - 2):
        return refiner, ""  # on considère la Vn non valide

    return refiner, refined


async def run_one(spec: AgentSpec, specs: List[AgentSpec], agents: Dict[str, AssistantAgent], rng: random.Random, sem: asyncio.Semaphore):
    """
    Produit V1..Vn pour un agent, avec rebonds et arrêt budget.
    """
    async with sem:
        versions: List[Tuple[str, str]] = []  # (label, text)
        refiners: List[str] = []

        # V1 par l'auteur
        v1 = await run_agent_timeout(agents[spec.name], build_task_prompt_v1())
        versions.append(("Idée V1", v1))

        current = v1
        for round_idx in range(2, ROUNDS + 1):
            refiner, refined = await refine_once(agents, specs, spec.name, current, rng)
            if refined.strip():
                versions.append((f"Idée V{round_idx} (améliorée)", refined))
                refiners.append(refiner)
                current = refined
            else:
                # pas de rebond ou rebond non valide => stop
                break

        return spec, versions, refiners


def write_markdown(spec: AgentSpec, versions: List[Tuple[str, str]], refiners: List[str]) -> None:
    IDEA_DIR.mkdir(exist_ok=True)
    out = IDEA_DIR / f"idea_{spec.idx:02d}.md"

    lines = []
    lines.append(f"# {spec.name}\n")
    lines.append(f"Tags: {', '.join(spec.tags)}\n\n")

    ref_i = 0
    for label, text in versions:
        lines.append(f"## {label}\n")
        if "V" in label and "améliorée" in label:
            # associer le refiner si dispo
            if ref_i < len(refiners) and refiners[ref_i]:
                lines.append(f"_Refiner: {refiners[ref_i]}_\n\n")
            ref_i += 1
        lines.append((text or "(vide)").strip() + "\n\n")
        lines.append("---\n\n")

    out.write_text("".join(lines), encoding="utf-8")


async def main() -> None:
    load_dotenv(override=True)
    rng = random.Random(SEED)
    sem = asyncio.Semaphore(CONCURRENCY)

    # Charger registry
    if not REGISTRY_PATH.exists():
        raise RuntimeError("registry.json introuvable. Lance d’abord world_day5.py (version registry).")

    specs = parse_registry()

    # Importer et instancier les agents générés
    agents: Dict[str, AssistantAgent] = {}
    for sp in specs:
        mod_path = GEN_DIR / f"{sanitize_filename(sp.name)}.py"
        if not mod_path.exists():
            raise RuntimeError(f"Module manquant: {mod_path}. Lance world_day5.py pour générer les modules.")
        mod = dynamic_import(mod_path, f"generated_{sp.name}")
        agents[sp.name] = mod.build()

    print(f"[ITER] loaded {len(agents)} agents from {GEN_DIR}", flush=True)
    print(f"[ITER] rounds={ROUNDS} relay_prob={RELAY_PROB} seed={SEED} concurrency={CONCURRENCY}", flush=True)

    tasks = [run_one(sp, specs, agents, rng, sem) for sp in specs]
    results = await asyncio.gather(*tasks)

    for sp, versions, refiners in results:
        write_markdown(sp, versions, refiners)

    print(f"[ITER] saved ideas to {IDEA_DIR}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
