# src/2_train_model.py
import logging
import random
import os
import numpy as np
import pandas as pd
import torch
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    # EarlyStoppingCallback foi removido para garantir a compatibilidade
)

# =======================
# Logging: filtra avisos (opcional)
class _DropDeprecatedTokenizerMsg(logging.Filter):
    _needle = "Trainer.tokenizer is now deprecated"
    def filter(self, record: logging.LogRecord) -> bool:
        return _DropDeprecatedTokenizerMsg._needle not in str(record.getMessage())

for name in [
    "transformers.trainer",
    "transformers.trainer_seq2seq",
    "transformers.trainer_utils",
    "transformers.generation.utils",
]:
    logging.getLogger(name).addFilter(_DropDeprecatedTokenizerMsg())
# =======================

# --- Configuration ---
BASE_MODEL = "google/mt5-base"
TRAINING_DATA_PATH = "../training_artifacts/hybrid_train.csv"
VALIDATION_DATA_PATH = "../training_artifacts/hybrid_validation.csv"
CHECKPOINT_DIR = "../model_checkpoint"
FINAL_MODEL_DIR = "../final_model"
SEED = 42


# Métricas
bleu_metric = evaluate.load("sacrebleu")
chrf_metric = evaluate.load("chrf")

def set_seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Processor (tokenizer)
processor = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, legacy=False)

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    labels = np.where(labels != -100, labels, processor.pad_token_id)
    decoded_preds  = processor.batch_decode(preds,  skip_special_tokens=True)
    decoded_labels = processor.batch_decode(labels, skip_special_tokens=True)

    decoded_preds  = [p.strip() for p in decoded_preds]
    references     = [[l.strip()] for l in decoded_labels]

    bleu = bleu_metric.compute(predictions=decoded_preds, references=references)["score"]
    chrf = chrf_metric.compute(predictions=decoded_preds, references=[r[0] for r in references])["score"]
    return {"bleu": bleu, "chrf": chrf}

def run_training():
    set_seed_all(SEED)

    # Carrega datasets
    train_df = pd.read_csv(TRAINING_DATA_PATH)
    val_df   = pd.read_csv(VALIDATION_DATA_PATH)
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset   = Dataset.from_pandas(val_df)

    # Modelo
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"--- Usando dispositivo: {device.upper()} ---")
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL).to(device)

    model.config.length_penalty = 1.05
    model.config.repetition_penalty = 1.05
    model.config.no_repeat_ngram_size = 3

    # Preprocess
    def preprocess_function(examples):
        prefix = "refine to brazilian portuguese: "
        inputs = [prefix + str(doc) for doc in examples["source_text"]]
        
        model_inputs = processor(inputs, max_length=512, truncation=True)
        labels = processor(text_target=examples["target_text"], max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_dataset.map(preprocess_function, batched=True, remove_columns=train_dataset.column_names)
    tokenized_val   = val_dataset.map(preprocess_function,   batched=True, remove_columns=val_dataset.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer=processor, model=model)

    # =========================================================================
    # CONFIGURAÇÃO DE COMPATIBILIDADE
    # Usa nomes de parâmetros mais antigos para funcionar com o ambiente.
    # =========================================================================
    per_device_train_batch_size = 1
    gradient_accumulation_steps = 4
    # Calcula os passos por época para a avaliação
    steps_per_epoch = len(tokenized_train) // (per_device_train_batch_size * gradient_accumulation_steps)

    training_args = Seq2SeqTrainingArguments(
        output_dir=CHECKPOINT_DIR,
        do_eval=True,                     
        eval_steps=steps_per_epoch,        
        save_steps=steps_per_epoch,        
        learning_rate=2e-5,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        optim="adamw_8bit",
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=15,
        predict_with_generate=True,
        generation_max_length=128,
        generation_num_beams=4,
        fp16=False,
        logging_dir=f"{CHECKPOINT_DIR}/logs",
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        data_collator=data_collator,
        tokenizer=processor,
        compute_metrics=compute_metrics,
    )

    print("\n--- Starting Model Training ---")
    trainer.train()
    print("--- Training Complete ---")

    trainer.save_model(FINAL_MODEL_DIR)
    print(f"Best model saved to {FINAL_MODEL_DIR}")

if __name__ == "__main__":
    run_training()