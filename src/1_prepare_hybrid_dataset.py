# src/1_prepare_hybrid_dataset.py
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from deep_translator import GoogleTranslator
from tqdm import tqdm
from utils import parse_subtitle_file, is_target_file, extract_lang_code, is_target_lang_code

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALIGNED_INPUT_DIR = PROJECT_ROOT / "data" / "aligned_input"
OUTPUT_DIR = PROJECT_ROOT / "training_artifacts"
PRIMARY_SOURCE_LANG = "en" # Idioma usado para gerar o rascunho do Google

def create_hybrid_dataset():
    """
    Cria um dataset de "Síntese e Refinamento".
    A entrada para a IA será o rascunho do Google + todos os outros idiomas.
    A saída será a tradução humana "ouro".
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    all_training_rows = []
    print("--- Starting Hybrid Dataset Preparation ---")
    translator = GoogleTranslator(source='auto', target='pt')

    for bundle_dir in ALIGNED_INPUT_DIR.iterdir():
        if not bundle_dir.is_dir():
            continue

        print(f"\nProcessing bundle: {bundle_dir.name}")
        all_files = list(bundle_dir.glob("*.srt")) + list(bundle_dir.glob("*.ass"))

        gold_file = next((f for f in all_files if is_target_file(f.name)), None)
        primary_source_file = next((f for f in all_files if (extract_lang_code(f.name) or "").lower() == PRIMARY_SOURCE_LANG), None)
        
        if not gold_file or not primary_source_file:
            print(f"  - WARNING: Missing gold or primary '{PRIMARY_SOURCE_LANG}' file. Skipping.")
            continue

        gold_dialogues = parse_subtitle_file(gold_file)
        primary_source_dialogues = parse_subtitle_file(primary_source_file)
        
        if len(gold_dialogues) != len(primary_source_dialogues) or not gold_dialogues:
            print("  - WARNING: Mismatched or empty dialogues. Skipping.")
            continue

        # Filtra linhas vazias ANTES de enviar para a API para economizar requisições
        non_empty_sources = [s for s in primary_source_dialogues if s]
        
        print(f"  - Translating {len(non_empty_sources)} non-empty lines from '{primary_source_file.name}' to create drafts...")
        
        # Gera os rascunhos
        translated_drafts = []
        try:
            translated_drafts = translator.translate_batch(non_empty_sources)
        except Exception as e:
            print(f"  - ERROR during batch translation: {e}. Skipping bundle.")
            continue
        
        # Mapeia de volta para a lista original, preservando as linhas vazias
        draft_map = {orig: trans for orig, trans in zip(non_empty_sources, translated_drafts)}
        draft_translations = [draft_map.get(s, "") for s in primary_source_dialogues]

        context_dialogues_map = {}
        other_source_files = [f for f in all_files if f != gold_file]
        for src_file in other_source_files:
            lang_code = extract_lang_code(src_file.name)
            if lang_code and not is_target_lang_code(lang_code):
                dialogues = parse_subtitle_file(src_file)
                if len(dialogues) == len(gold_dialogues):
                    context_dialogues_map[lang_code] = dialogues
        
        num_lines = len(gold_dialogues)
        for i in range(num_lines):
            draft = str(draft_translations[i]) if draft_translations and i < len(draft_translations) else ""
            gold = str(gold_dialogues[i])
            
            if not draft or not gold:
                continue

            # Garante ordem consistente do contexto
            sorted_context_keys = sorted(context_dialogues_map.keys())
            context_parts = [f"<{lang}> {context_dialogues_map[lang][i]}" for lang in sorted_context_keys]
            context_str = " ".join(context_parts)
            
            source_text = f"<draft> {draft} {context_str}".strip()
            
            all_training_rows.append({
                "source_text": source_text,
                "target_text": gold
            })

    if not all_training_rows:
        print("\nERROR: No valid data pairs were created.")
        return

    df = pd.DataFrame(all_training_rows)
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    train_path = OUTPUT_DIR / "hybrid_train.csv"
    val_path = OUTPUT_DIR / "hybrid_validation.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print("\n--- Hybrid Dataset Complete! ---")
    print(f"  - Training data: {len(train_df)} samples saved to {train_path}")
    print(f"  - Validation data: {len(val_df)} samples saved to {val_path}")

if __name__ == "__main__":
    create_hybrid_dataset()