# src/utils.py
import re
from pathlib import Path
import pysrt
import pysubs2

# =========================
# Linguagens / Alvos
# =========================
TARGET_LANG_ALIASES = [
    "ptbr", "pt-br", "pt_br", "ptb", "ptbt", "brazilian",
    "portugues-brasil", "portuguese-br"
]

def is_target_file(filename: str) -> bool:
    """
    Retorna True se o nome de arquivo contém algum alias do idioma alvo (pt-BR).
    """
    filename_lower = filename.lower()
    return any(alias in filename_lower for alias in TARGET_LANG_ALIASES)

def is_target_lang_code(code: str) -> bool:
    """
    Retorna True se um código de idioma (ex.: 'pt-br', 'ptbr') é mapeável ao alvo (pt-BR).
    """
    code = (code or "").lower()
    return any(alias in code for alias in TARGET_LANG_ALIASES)

# =========================
# Regex / Parsing
# =========================
ASS_DIALOGUE_REGEX = re.compile(r"Dialogue:.*?,.*?,.*?,.*?,.*?,.*?,.*?,.*?,.*?,(.*)")

# Captura algo do tipo .en., -pt-br., _es. etc.
LANG_CODE_REGEX = re.compile(r"[._-]([a-z]{2,3}(?:[a-z0-9_-]*?))\.", re.IGNORECASE)

def extract_lang_code(filename: str):
    """
    Extrai um código de idioma do nome do arquivo (ex.: 'sub_pt-br.srt' -> 'pt-br').
    Fallback: se o stem tiver 2-3 chars, assume como code.
    """
    match = LANG_CODE_REGEX.search(filename)
    if match:
        return match.group(1).lower()
    stem = Path(filename).stem
    if 2 <= len(stem) <= 3:
        return stem.lower()
    return None

def clean_text(text: str) -> str:
    """
    Remove tags de formatação comuns em SRT/ASS e normaliza quebras de linha.
    """
    if text is None:
        return ""
    # Remove {tags} e <tags>
    text = re.sub(r"\{.*?\}", "", text)
    text = re.sub(r"<.*?>", "", text)
    # Normaliza quebras
    text = text.replace("\\N", " ").replace("\n", " ")
    # Espaços extras
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def parse_subtitle_file(file_path: Path):
    """
    Lê .srt ou .ass e retorna lista de falas limpas (str).
    Retorna [] se não conseguir parsear.
    """
    file_path = Path(file_path)
    dialogues = []
    try:
        if file_path.suffix.lower() == ".srt":
            subs = pysrt.open(str(file_path), encoding="utf-8")
            for sub in subs:
                dialogues.append(clean_text(sub.text))
        elif file_path.suffix.lower() == ".ass":
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    m = ASS_DIALOGUE_REGEX.match(line)
                    if m:
                        dialogues.append(clean_text(m.group(1)))
        else:
            print(f"WARNING: Unsupported file type skipped: {file_path.name}")
            return []
    except Exception as e:
        print(f"ERROR: Could not parse file {file_path.name}. Reason: {e}")
        return []
    return dialogues

# =========================
# Alinhamento temporal
# =========================
MIN_OVERLAP_MILLISECONDS = 100  # 0.1s

def _time_overlap_ms(ref_event, cand_event) -> int:
    overlap_start = max(ref_event.start, cand_event.start)
    overlap_end = min(ref_event.end, cand_event.end)
    return max(0, overlap_end - overlap_start)

def find_best_match_by_time(reference_event, candidate_subs):
    """
    Retorna o evento em candidate_subs com maior sobreposição temporal com reference_event,
    respeitando um mínimo de 100ms. Caso não haja, retorna None.
    """
    best_match = None
    max_overlap = -1
    for event in candidate_subs:
        overlap = _time_overlap_ms(reference_event, event)
        if overlap > max_overlap:
            max_overlap = overlap
            best_match = event
    return best_match if max_overlap > MIN_OVERLAP_MILLISECONDS else None
