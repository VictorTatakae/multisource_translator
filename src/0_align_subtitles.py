from pathlib import Path
import pysubs2
from utils import is_target_file, find_best_match_by_time

# --- Configuration ---
PROJECT_ROOT = Path(__file__).parent.parent
INPUT_DIR = PROJECT_ROOT / "data" / "input"
ALIGNED_DIR = PROJECT_ROOT / "data" / "aligned_input"

def align_bundles():
    """
    Alinha todas as legendas de cada bundle com base no tempo da legenda alvo (pt-BR).
    """
    ALIGNED_DIR.mkdir(exist_ok=True)
    print("--- Starting Subtitle Alignment Process ---")

    for bundle_dir in INPUT_DIR.iterdir():
        if not bundle_dir.is_dir():
            continue

        print(f"\nProcessing bundle: {bundle_dir.name}")
        bundle_aligned_dir = ALIGNED_DIR / bundle_dir.name
        bundle_aligned_dir.mkdir(exist_ok=True)

        all_files = list(bundle_dir.glob("*.srt")) + list(bundle_dir.glob("*.ass"))

        gold_file = next((f for f in all_files if is_target_file(f.name)), None)
        if not gold_file:
            print(f"  WARNING: No target language file found in {bundle_dir.name}. Skipping.")
            continue

        try:
            reference_subs = pysubs2.load(str(gold_file), encoding="utf-8")
            reference_subs.save(str(bundle_aligned_dir / gold_file.name))
            print(f"  - Reference file '{gold_file.name}' copied.")
        except Exception as e:
            print(f"  ERROR: Could not load reference file {gold_file.name}. Skipping bundle. Reason: {e}")
            continue

        source_files = [f for f in all_files if f != gold_file]

        for src_file in source_files:
            try:
                candidate_subs = pysubs2.load(str(src_file), encoding="utf-8")
                aligned_subs = pysubs2.SSAFile()
                for ref_event in reference_subs:
                    match = find_best_match_by_time(ref_event, candidate_subs)
                    
                    new_event = pysubs2.SSAEvent(
                        start=ref_event.start,
                        end=ref_event.end,
                        text=match.text if match else ""
                    )
                    aligned_subs.events.append(new_event)
                
                output_path = bundle_aligned_dir / src_file.name
                aligned_subs.save(str(output_path))
                print(f"  - Aligned and saved '{src_file.name}'.")
            except Exception as e:
                print(f"  ERROR processing {src_file.name}. Skipping file. Reason: {e}")

    print("\n--- Alignment Process Complete ---")
    print(f"Aligned files are saved in: {ALIGNED_DIR}")

if __name__ == "__main__":
    align_bundles()