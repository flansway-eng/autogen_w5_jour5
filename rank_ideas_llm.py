import os
import asyncio
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._transformation.registry import get_transformer
import autogen_ext.models.openai._transformation.registry as registry_mod

IDEAS_DIR = Path("ideas")

def discover_openai_families() -> list[str]:
    fams = set()
    for name in dir(registry_mod):
        try:
            val = getattr(registry_mod, name)
        except Exception:
            continue
        if isinstance(val, dict) and "openai" in val and isinstance(val["openai"], dict):
            for k in val["openai"].keys():
                fams.add(str(k))
    return sorted(fams)

def detect_supported_family(model_name: str) -> str:
    fams = discover_openai_families()
    if not fams:
        raise RuntimeError("No model families discovered in autogen-ext registry.")
    forced = (os.getenv("AUTOGEN_MODEL_FAMILY") or "").strip()
    if forced:
        get_transformer("openai", model_name, forced)
        return forced
    for fam in fams:
        try:
            get_transformer("openai", model_name, fam)
            return fam
        except Exception:
            continue
    raise RuntimeError(f"No compatible transformer. Families={fams}")

def build_judge() -> AssistantAgent:
    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    base_url = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
    model = (os.getenv("DEEPSEEK_MODEL") or "deepseek-chat").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY missing")

    fam = detect_supported_family(model)
    client = OpenAIChatCompletionClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        model_info={
            "family": fam,
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "structured_output": False,
        },
        include_name_in_message=False,
        add_name_prefixes=True,
    )

    return AssistantAgent(
        name="judge",
        model_client=client,
        system_message=(
            "Tu es un jury business très rigoureux.\n"
            "Contexte: Afrique francophone.\n"
            "Tu dois classer des idées business.\n"
            "Critères: valeur client, faisabilité (90 jours), différenciation, monétisation, go-to-market.\n"
            "Réponds en français, structuré, sans blabla."
        ),
    )

def read_text(p: Path, max_chars: int = 6000) -> str:
    t = p.read_text(encoding="utf-8", errors="replace")
    return t[:max_chars]

def extract_last_text(result) -> str:
    last = ""
    for m in reversed(getattr(result, "messages", [])):
        if getattr(m, "type", "") == "TextMessage" and getattr(m, "source", "") != "user":
            c = getattr(m, "content", "")
            if isinstance(c, str) and c.strip():
                last = c.strip()
                break
    return last or "(no text)"

async def main() -> None:
    load_dotenv(override=True)

    files = sorted(IDEAS_DIR.glob("idea_*.md"))
    if not files:
        print("Aucun fichier ideas/idea_*.md trouvé.")
        return

    payloads: List[Tuple[str, str]] = [(f.name, read_text(f)) for f in files]

    judge = build_judge()

    prompt = "Voici des idées business (format markdown). Classe-les et donne un TOP 3.\n\n"
    for name, content in payloads:
        prompt += f"=== {name} ===\n{content}\n\n"

    prompt += (
        "\nSORTIE OBLIGATOIRE:\n"
        "1) TOP 3 (ordre 1→3) avec: nom du fichier + nom du concept + score /10\n"
        "2) Pour chaque TOP 3: MVP 90 jours (3 features) + pricing + 1 canal d'acquisition\n"
        "3) Recommandation: lequel piloter en premier et pourquoi (5 lignes max)\n"
    )

    r = await judge.run(task=prompt)
    print(extract_last_text(r))

if __name__ == "__main__":
    asyncio.run(main())
