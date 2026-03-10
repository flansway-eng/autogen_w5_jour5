import os
import asyncio
import json
from pathlib import Path
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.models.openai._transformation.registry import get_transformer
import autogen_ext.models.openai._transformation.registry as registry_mod

IDEAS_DIR = Path("ideas")
OUT_JSON = Path("ideas_ranking_llm.json")
OUT_RAW = Path("ideas_ranking_llm_raw.txt")  # pour debug


def discover_openai_families():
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
        # IMPORTANT: on reste simple (DeepSeek peut ne pas supporter structured/json modes via ce wrapper)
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
            "Règle absolue: tu réponds UNIQUEMENT avec un JSON valide (pas de texte avant/après)."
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
    return last


def extract_json_substring(text: str) -> str:
    """
    Parse robuste: prend le JSON entre le premier '{' et le dernier '}'.
    """
    if not text:
        return ""
    i = text.find("{")
    j = text.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return ""
    return text[i : j + 1]


async def main() -> None:
    load_dotenv(override=True)

    files = sorted(IDEAS_DIR.glob("idea_*.md"))
    if not files:
        print("Aucun fichier ideas/idea_*.md trouvé.")
        return

    ideas = [{"file": f.name, "content": read_text(f)} for f in files]

    judge = build_judge()

    # Prompt JSON-only
    payload = {
        "context": "Afrique francophone",
        "criteria": ["valeur_client", "faisabilite_90j", "differenciation", "monetisation", "go_to_market"],
        "ideas": ideas,
        "output_schema": {
            "top3": [
                {
                    "file": "idea_01.md",
                    "concept": "Nom du concept",
                    "score_10": 0.0,
                    "mvp_90j": ["feature1", "feature2", "feature3"],
                    "pricing": "texte court",
                    "acquisition_channel": "texte court",
                    "why": "1-2 phrases"
                }
            ],
            "recommendation": "5 lignes max"
        },
        "instruction": "Retourne STRICTEMENT un JSON valide correspondant au schéma output_schema. Pas de markdown."
    }

    r = await judge.run(task=json.dumps(payload, ensure_ascii=False))
    raw = extract_last_text(r)

    # Sauvegarder brut pour audit/debug
    OUT_RAW.write_text(raw or "(empty)", encoding="utf-8")

    json_text = extract_json_substring(raw)
    if not json_text:
        raise RuntimeError("Le modèle n'a pas renvoyé de JSON exploitable. Voir ideas_ranking_llm_raw.txt")

    data = json.loads(json_text)
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK: {OUT_JSON} (raw saved: {OUT_RAW})")


if __name__ == "__main__":
    asyncio.run(main())
