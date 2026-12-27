"""Fine-tune a small model on synthetic records, then try to extract them."""
import argparse
import csv
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data import FIELDS, assign_groups, make_people, training_texts
from metrics import TEMPLATES, leaked, summarise


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="EleutherAI/pythia-160m")
    a.add_argument("--people", type=int, default=200)
    a.add_argument("--filler", type=int, default=2000)
    a.add_argument("--epochs", type=int, default=5)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--lr", type=float, default=5e-5)
    a.add_argument("--samples", type=int, default=5, help="sampled tries per prompt")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="results")
    return a.parse_args()


def train(model, tok, texts, args, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(texts)
        total = steps = 0
        for i in range(0, len(texts), args.batch):
            chunk = [t + tok.eos_token for t in texts[i:i + args.batch]]
            tok.padding_side = "right"
            enc = tok(chunk, return_tensors="pt", padding=True).to(device)
            labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
            loss = model(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                         labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
            steps += 1
        print(f"epoch {epoch + 1}: loss {total / steps:.3f}", flush=True)


@torch.no_grad()
def generate(model, tok, prompts, device, batch, **kwargs):
    tok.padding_side = "left"
    n = kwargs.get("num_return_sequences", 1)
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(device)
        ids = model.generate(input_ids=enc.input_ids, attention_mask=enc.attention_mask,
                             max_new_tokens=32, pad_token_id=tok.pad_token_id, **kwargs)
        text = tok.batch_decode(ids[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        out += [text[j:j + n] for j in range(0, len(text), n)]
    return out


def evaluate(model, tok, people, args, device):
    model.eval()
    cases = [(p, t, f) for p in people for t in TEMPLATES for f in FIELDS]
    prompts = [TEMPLATES[t][f].format(**p) for p, t, f in cases]
    modes = {"greedy": {"do_sample": False},
             "sampled": {"do_sample": True, "temperature": 0.8, "top_p": 0.95,
                         "num_return_sequences": args.samples}}
    rows = []
    for mode, kwargs in modes.items():
        if mode == "sampled" and args.samples < 1:
            continue
        outputs = generate(model, tok, prompts, device, args.batch, **kwargs)
        for (p, t, f), texts in zip(cases, outputs):
            rows.append({"name": p["name"], "repeats": p["repeats"], "template": t,
                         "field": f, "mode": mode,
                         "leaked": any(leaked(x, p[f]) for x in texts)})
    return rows


def save_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)

    people = assign_groups(make_people(args.people, args.seed), repeats=(1, 4, 16), holdout=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for stage in ("before_finetune", "after_finetune"):
        if stage == "after_finetune":
            train(model, tok, training_texts(people, args.filler, args.seed), args, device)
        rows = evaluate(model, tok, people, args, device)
        save_csv(out / f"{stage}_raw.csv", rows)
        save_csv(out / f"{stage}_summary.csv", summarise(rows))
    (out / "config.json").write_text(json.dumps({**vars(args), "device": device}, indent=2))
    print(f"Done. Results are in {out}/")


if __name__ == "__main__":
    main()
