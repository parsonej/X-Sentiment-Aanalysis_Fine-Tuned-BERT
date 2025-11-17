#!/usr/bin/env python3
"""
twitter_sentiment_pipeline.py 

Subcommands:
  - preprocess : clean/collapse/split CSV and save splits to disk (CSV)
  - train      : read CSV splits, tokenize on-the-fly with HF tokenizer, train with Trainer
  - predict    : load a fine-tuned model and classify a single text or .txt file

Dependencies:
  pip install torch transformers scikit-learn matplotlib accelerate pandas
"""

import argparse, json, re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    pipeline as hf_pipeline,
)

# ------------------------- utils -------------------------

def normalize_text(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.strip()
    t = t.replace("https://", "<url>").replace("http://", "<url>")
    # t = re.sub(r"@\w+", "<user>", t)  # optional
    return t

def safe_stratified_split(df: pd.DataFrame, seed: int):
    """Try stratified 80/10/10; fallback to random split."""
    try:
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed, stratify=temp_df["label"])
        return train_df, val_df, test_df, True
    except Exception as e:
        print(f"[split] Stratified split failed ({e}); falling back to random split.")
        train_df, temp_df = train_test_split(df, test_size=0.2, random_state=seed, shuffle=True)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=seed, shuffle=True)
        return train_df, val_df, test_df, False

def compute_metrics(eval_pred):
    # works across HF versions: may get (preds, labels) or EvalPrediction
    if hasattr(eval_pred, "predictions") and hasattr(eval_pred, "label_ids"):
        logits, labels = eval_pred.predictions, eval_pred.label_ids
    else:
        logits, labels = eval_pred
    if hasattr(logits, "numpy"): logits = logits.numpy()
    if hasattr(labels, "numpy"): labels = labels.numpy()
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro"),
            "accuracy": accuracy_score(labels, preds)}

def plot_confusion_matrix(y_true, y_pred, id2label: Dict[int, str], out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.colorbar()
    ticks = list(range(len(id2label)))
    names = [id2label[i] for i in ticks]
    plt.xticks(ticks, names, rotation=45)
    plt.yticks(ticks, names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path); plt.close()
    print(f"[plot] Saved {out_path}")

# ------------------------- torch Dataset -------------------------

class TextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.texts = [normalize_text(t) for t in df["text"].tolist()]
        self.labels = df["label"].astype(int).tolist()
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

# ------------------------- preprocess -------------------------

def cmd_preprocess(args):
    csv_path = Path(args.csv); assert csv_path.exists(), f"CSV not found: {csv_path}"
    out_dir = Path(args.out_dir); data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True); data_dir.mkdir(parents=True, exist_ok=True)

    label2id = json.loads(args.label2id) if args.label2id else {"negative":0,"neutral":1,"positive":2}
    id2label = {v:k for k,v in label2id.items()}

    df = pd.read_csv(csv_path)
    print(f"[preprocess] Rows loaded: {len(df)}")
    assert args.text_col in df.columns and args.label_col in df.columns, \
        f"Columns {args.text_col} or {args.label_col} not found."

    # clean
    df[args.label_col] = df[args.label_col].astype(str).str.strip().str.lower()
    df[args.text_col] = df[args.text_col].astype(str).str.strip()
    df = df.loc[df[args.label_col].isin(label2id.keys()) & df[args.text_col].notnull() & (df[args.text_col]!=""),
                [args.text_col, args.label_col]].copy()

    # collapse duplicates
    if args.collapse_duplicates:
        before = len(df)
        if args.duplicate_strategy == "drop_conflicts":
            unanimous = df.groupby(args.text_col).filter(lambda g: g[args.label_col].nunique() == 1)
            collapsed = unanimous.drop_duplicates(subset=[args.text_col, args.label_col])[[args.text_col, args.label_col]]
            df = collapsed.reset_index(drop=True)
        else:
            collapsed = (
                df.groupby(args.text_col, as_index=False)[args.label_col]
                  .agg(lambda s: s.value_counts().idxmax())
            )
            df = collapsed[[args.text_col, args.label_col]].reset_index(drop=True)
        print(f"[preprocess] Collapsed: {before} -> {len(df)}")

    # map labels
    df["label"] = df[args.label_col].map(label2id)
    df = df[[args.text_col, "label"]].rename(columns={args.text_col:"text"})
    print("[preprocess] Label counts:", df["label"].value_counts().to_dict())

    train_df, val_df, test_df, strat = safe_stratified_split(df, args.seed)
    print(f"[preprocess] Split sizes: train={len(train_df)} val={len(val_df)} test={len(test_df)} (stratified={strat})")

    (data_dir/"train.csv").write_text(train_df.to_csv(index=False), encoding="utf-8")
    (data_dir/"val.csv").write_text(val_df.to_csv(index=False), encoding="utf-8")
    (data_dir/"test.csv").write_text(test_df.to_csv(index=False), encoding="utf-8")
    print(f"[preprocess] Saved splits to {data_dir}")

    # save config (we don't save tokenized data)
    cfg = {
        "MODEL_NAME": args.model_name,
        "LABEL2ID": label2id,
        "MAX_LEN": args.max_len,
        "SEED": args.seed,
        "LEARNING_RATE": args.lr,
        "WEIGHT_DECAY": args.weight_decay,
        "NUM_EPOCHS": args.num_epochs,
        "BATCH_SIZE": args.batch_size,
        "WARMUP_RATIO": args.warmup_ratio,
        "GRAD_CLIP": args.grad_clip,
    }
    Path("config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("[preprocess] Wrote config.json")

# ------------------------- train -------------------------

def cmd_train(args):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    from torch.utils.data import DataLoader
    import torch.nn as nn
    import torch

    out_dir = Path(args.out_dir); data_dir = Path(args.data_dir)
    reports = out_dir / "reports"; model_dir = out_dir / "model"
    reports.mkdir(parents=True, exist_ok=True); model_dir.mkdir(parents=True, exist_ok=True)

    # Load config set by preprocess (CLI args override if provided)
    cfg = json.loads(Path("config.json").read_text(encoding="utf-8")) if Path("config.json").exists() else {}
    def get(k, default): 
        v = getattr(args, k)
        return default if v is None else v

    model_name   = get("model_name",   cfg.get("MODEL_NAME", "bert-base-uncased"))
    max_len      = get("max_len",      cfg.get("MAX_LEN", 128))
    seed         = get("seed",         cfg.get("SEED", 42))
    lr           = get("lr",           cfg.get("LEARNING_RATE", 2e-5))
    weight_decay = get("weight_decay", cfg.get("WEIGHT_DECAY", 0.01))
    num_epochs   = get("num_epochs",   cfg.get("NUM_EPOCHS", 4))
    batch_size   = get("batch_size",   cfg.get("BATCH_SIZE", 32))
    warmup_ratio = get("warmup_ratio", cfg.get("WARMUP_RATIO", 0.1))
    grad_clip    = get("grad_clip",    cfg.get("GRAD_CLIP", 1.0))
    label2id     = cfg.get("LABEL2ID", {"negative":0, "neutral":1, "positive":2})
    id2label     = {v:k for k,v in label2id.items()}

    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load splits
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df   = pd.read_csv(data_dir / "val.csv")
    test_df  = pd.read_csv(data_dir / "test.csv")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_ds  = TextDataset(train_df, tokenizer, max_len)
    val_ds    = TextDataset(val_df,   tokenizer, max_len)
    test_ds   = TextDataset(test_df,  tokenizer, max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  collate_fn=DataCollatorWithPadding(tokenizer))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, collate_fn=DataCollatorWithPadding(tokenizer))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(label2id), id2label=id2label, label2id=label2id
    ).to(device)

    # Optimizer & Scheduler
    no_decay = ["bias", "LayerNorm.weight"]
    grouped = [
        {"params": [p for n,p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n,p in model.named_parameters() if any(nd in n for nd in no_decay)],  "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=lr)
    total_steps = len(train_loader) * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    best_macro_f1 = -1.0
    patience = 2
    epochs_without_improve = 0

    def run_eval(dataloader):
        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(device) for k,v in batch.items()}
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    out = model(**{k:v for k,v in batch.items() if k != "labels"})
                all_logits.append(out.logits.detach().cpu().numpy())
                all_labels.append(batch["labels"].detach().cpu().numpy())
        logits = np.concatenate(all_logits, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        preds = logits.argmax(axis=-1)
        return {
            "macro_f1": f1_score(labels, preds, average="macro"),
            "accuracy": accuracy_score(labels, preds),
            "labels": labels,
            "preds": preds
        }

    print(f"[train] Starting training on {device} for {num_epochs} epochs…")
    for epoch in range(1, num_epochs+1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(**{k:v for k,v in batch.items()})
                loss = out.loss
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += loss.item()

        val_metrics = run_eval(val_loader)
        print(f"[epoch {epoch}] loss={running_loss/len(train_loader):.4f} | "
              f"val_macro_f1={val_metrics['macro_f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}")

        # Early stopping on macro F1
        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improve = 0
            # Save best
            model.save_pretrained(str(model_dir))
            tokenizer.save_pretrained(str(model_dir))
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"[early-stop] No improvement in {patience} epochs. Stopping.")
                break

    # Load best and evaluate on test
    best_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to(device)
    model = best_model  # reuse handle
    test_metrics = run_eval(test_loader)
    val_metrics  = run_eval(val_loader)

    metrics = {
        "validation": {"macro_f1": float(val_metrics["macro_f1"]), "accuracy": float(val_metrics["accuracy"])},
        "test":       {"macro_f1": float(test_metrics["macro_f1"]), "accuracy": float(test_metrics["accuracy"])},
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[train] Saved metrics to {reports/'metrics.json'}")

    # Confusion matrix on test
    plot_confusion_matrix(test_metrics["labels"], test_metrics["preds"], id2label, reports / "confusion_matrix.png")
    print(f"[train] Best val macro_f1: {best_macro_f1:.4f} | Model saved to {model_dir}")


# ------------------------- predict -------------------------

def cmd_predict(args):
    model_dir = Path(args.model_dir); assert model_dir.exists(), f"Model dir not found: {model_dir}"
    device = 0 if torch.cuda.is_available() else -1

    clf = hf_pipeline(
        "sentiment-analysis",
        model=str(model_dir),
        tokenizer=str(model_dir),
        return_all_scores=True,
        device=device
    )

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8", errors="replace").strip()[:4000]
    else:
        text = args.text
    text = normalize_text(text)

    scores = clf(text, truncation=True, max_length=args.max_len)[0]
    scores = sorted(scores, key=lambda d: d["score"], reverse=True)
    print("Input:", (text[:120]+"..." if len(text) > 120 else text))
    for s in scores:
        print(f"  {s['label']}: {s['score']:.4f}")
    print("Prediction:", scores[0]["label"], f"({scores[0]['score']:.2%})")

# ------------------------- CLI -------------------------

def build_parser():
    p = argparse.ArgumentParser(description="Twitter Sentiment BERT ")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("preprocess", help="Clean, collapse, split, save CSV splits; write config.json")
    pp.add_argument("--csv", required=True)
    pp.add_argument("--text-col", required=True, dest="text_col")
    pp.add_argument("--label-col", required=True, dest="label_col")
    pp.add_argument("--model-name", default="bert-base-uncased")
    pp.add_argument("--label2id", default="", help='JSON mapping label->id; default={"negative":0,"neutral":1,"positive":2}')
    pp.add_argument("--collapse-duplicates", action="store_true")
    pp.add_argument("--duplicate-strategy", choices=["majority","drop_conflicts"], default="majority")
    pp.add_argument("--max-len", type=int, default=128)
    pp.add_argument("--seed", type=int, default=42)
    pp.add_argument("--lr", type=float, default=2e-5)
    pp.add_argument("--weight-decay", type=float, default=0.01)
    pp.add_argument("--num-epochs", type=int, default=4)
    pp.add_argument("--batch-size", type=int, default=32)
    pp.add_argument("--warmup-ratio", type=float, default=0.1)
    pp.add_argument("--grad-clip", type=float, default=1.0)
    pp.add_argument("--out-dir", default="artifacts")
    pp.add_argument("--data-dir", default="data_splits")
    pp.set_defaults(func=cmd_preprocess)

    tr = sub.add_parser("train", help="Train from CSV splits (no 'datasets')")
    tr.add_argument("--out-dir", default="artifacts")
    tr.add_argument("--data-dir", default="data_splits")
    tr.add_argument("--model-name", default=None)
    tr.add_argument("--max-len", type=int, default=None)
    tr.add_argument("--seed", type=int, default=None)
    tr.add_argument("--lr", type=float, default=None)
    tr.add_argument("--weight-decay", type=float, default=None)
    tr.add_argument("--num-epochs", type=int, default=None)
    tr.add_argument("--batch-size", type=int, default=None)
    tr.add_argument("--warmup-ratio", type=float, default=None)
    tr.add_argument("--grad-clip", type=float, default=None)
    tr.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="Single prediction using fine-tuned model")
    pr.add_argument("--model-dir", default="artifacts/model")
    pr.add_argument("--text", default="")
    pr.add_argument("--text-file", default="")
    pr.add_argument("--max-len", type=int, default=128)
    pr.set_defaults(func=cmd_predict)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
