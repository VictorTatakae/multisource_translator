# src/4_eval_sample.py
import os
os.environ["TRANSFORMERS_NO_TORCHVISION"] = "1" # Evita carregar libs de visão

import argparse
import json
from pathlib import Path
import torch
import pandas as pd
import evaluate
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def batched_translate(texts, tokenizer, model, device, batch_size=16, num_beams=4, gen_max_len=128):
    """
    Refina uma lista de textos em lotes.
    """
    model.eval()
    outs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Gerando previsões"):
            batch = texts[i:i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            gen = model.generate(
                **enc,
                max_length=gen_max_len,
                num_beams=num_beams
            )
            dec = tokenizer.batch_decode(gen, skip_special_tokens=True)
            outs.extend([s.strip() for s in dec])
    return outs

def main():
    parser = argparse.ArgumentParser(
        description="Avalia o modelo final (BLEU/chrF) em um arquivo CSV."
    )
    parser.add_argument("--model_dir", type=str, default="../final_model")
    parser.add_argument("--data_csv", type=str, default="../training_artifacts/hybrid_validation.csv")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default="../eval_artifacts")
    parser.add_argument("--prefix", type=str, default="refine to brazilian portuguese: ")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data_csv)
    sources = df["source_text"].astype(str).tolist()
    targets = df["target_text"].astype(str).tolist()
    prefixed_inputs = [args.prefix + s for s in sources]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Dispositivo: {device.upper()} ---")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True, legacy=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(device)

    preds = batched_translate(
        prefixed_inputs, tokenizer, model, device,
        batch_size=args.batch_size, num_beams=args.num_beams
    )

    bleu = evaluate.load("sacrebleu")
    chrf = evaluate.load("chrf")
    references = [[t.strip()] for t in targets]

    bleu_score = bleu.compute(predictions=preds, references=references)["score"]
    chrf_score = chrf.compute(predictions=preds, references=[r[0] for r in references])["score"]

    metrics = {
        "bleu": bleu_score,
        "chrf": chrf_score,
        "num_samples": len(df)
    }

    metrics_path = out_dir / "metrics.json"
    preds_path = out_dir / "predictions.csv"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    pd.DataFrame({
        "source_text": sources,
        "target_text": targets,
        "prediction": preds
    }).to_csv(preds_path, index=False)

    print("\n=== RESULTADOS DA AVALIAÇÃO ===")
    print(f"BLEU : {bleu_score:.4f}")
    print(f"chrF : {chrf_score:.4f}")
    print(f"Predições salvas em: {preds_path}")
    print(f"Métricas salvas em : {metrics_path}")

if __name__ == "__main__":
    main()