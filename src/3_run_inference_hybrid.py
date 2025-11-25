# src/3_run_inference_hybrid.py
import torch
from pathlib import Path
import pysubs2
from deep_translator import GoogleTranslator
from utils import clean_text, extract_lang_code, parse_subtitle_file
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm

# --- Configuration ---
PROJECT_ROOT = Path(__file__).parent.parent
TRANSLATION_INPUT_DIR = PROJECT_ROOT / "data" / "translate_this"
FINAL_MODEL_DIR = PROJECT_ROOT / "final_model"
OUTPUT_SUFFIX = "_pt-br_refined"
PRIMARY_SOURCE_LANG = "en" # Idioma da fonte primária que será traduzida pela API

def hybrid_translation(bundle_dir: Path, api_translator, local_model, tokenizer, device, batch_size=16):
    """
    Executa o processo de tradução híbrida em uma pasta.
    """
    all_files = list(bundle_dir.glob("*.srt")) + list(bundle_dir.glob("*.ass"))
    
    primary_source_file = next((f for f in all_files if (extract_lang_code(f.name) or "").lower() == PRIMARY_SOURCE_LANG), None)
    if not primary_source_file:
        print(f"  - ERRO: Fonte primária '{PRIMARY_SOURCE_LANG}' não encontrada.")
        return

    print(f"  - Lendo template e fonte primária de: '{primary_source_file.name}'")
    subs_template = pysubs2.load(str(primary_source_file), encoding="utf-8")
    primary_source_dialogues = [clean_text(event.text) for event in subs_template]
    num_lines = len(primary_source_dialogues)

    # Filtra linhas vazias para economizar API
    non_empty_sources = [s for s in primary_source_dialogues if s]
    print(f"  - Etapa 1: Gerando {len(non_empty_sources)} rascunhos com a API do Google...")
    
    translated_drafts = []
    try:
        translated_drafts = api_translator.translate_batch(non_empty_sources)
    except Exception as e:
        print(f"  - ERROR during batch translation: {e}. Skipping bundle.")
        return
        
    draft_map = {orig: trans for orig, trans in zip(non_empty_sources, translated_drafts)}
    draft_translations = [draft_map.get(s, "") for s in primary_source_dialogues]

    print("  - Carregando idiomas de contexto adicionais...")
    context_dialogues_map = {}
    for src_file in all_files:
        lang_code = extract_lang_code(src_file.name)
        if lang_code:
            dialogues = parse_subtitle_file(src_file)
            if len(dialogues) == num_lines:
                context_dialogues_map[lang_code] = dialogues

    super_inputs = []
    prefix = "refine to brazilian portuguese: "
    sorted_context_keys = sorted(context_dialogues_map.keys())
    for i in range(num_lines):
        draft = str(draft_translations[i]) if draft_translations and i < len(draft_translations) else ""
        context_parts = [f"<{lang}> {context_dialogues_map[lang][i]}" for lang in sorted_context_keys]
        context_str = " ".join(context_parts)
        super_inputs.append(f"{prefix}<draft> {draft} {context_str}".strip())
    
    print("  - Etapa 2: Refinando com o modelo local...")
    final_translations = []
    local_model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(super_inputs), batch_size), desc="  - Refinando"):
            batch = super_inputs[i:i + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            outputs = local_model.generate(**inputs, max_length=128, num_beams=4)
            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            final_translations.extend(decoded)
            
    for i, event in enumerate(subs_template):
        event.text = final_translations[i]

    output_filename = f"{primary_source_file.stem.replace('.'+PRIMARY_SOURCE_LANG, '')}{OUTPUT_SUFFIX}{primary_source_file.suffix}"
    output_path = bundle_dir / output_filename
    subs_template.save(str(output_path), encoding='utf-8')
    print(f"  - SUCESSO! Arquivo final salvo em: '{output_path}'")

def run_hybrid_inference():
    """
    Função principal que carrega os modelos e processa as pastas.
    """
    TRANSLATION_INPUT_DIR.mkdir(exist_ok=True)
    print("--- Tradutor Híbrido com Refinamento ---")

    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(FINAL_MODEL_DIR, use_fast=True, legacy=False)
        local_model = AutoModelForSeq2SeqLM.from_pretrained(FINAL_MODEL_DIR).to(device)
        print(f"Modelo de Refinamento carregado com sucesso em: {device.upper()}!")
    except OSError:
        print(f"ERRO: Modelo não encontrado em '{FINAL_MODEL_DIR}'.")
        return
        
    api_translator = GoogleTranslator(source='auto', target='pt')
    
    print(f"Procurando por pastas para traduzir em: '{TRANSLATION_INPUT_DIR}'")
    subdirectories = [d for d in TRANSLATION_INPUT_DIR.iterdir() if d.is_dir()]
    if not subdirectories:
        print("Nenhuma pasta encontrada.")
        return

    for bundle_dir in subdirectories:
        print(f"\n--- Processando pasta: {bundle_dir.name} ---")
        try:
            hybrid_translation(bundle_dir, api_translator, local_model, tokenizer, device)
        except Exception as e:
            print(f"  - ERRO INESPERADO ao processar a pasta: {e}")
            
    print("\n--- Processo concluído! ---")

if __name__ == "__main__":
    run_hybrid_inference()