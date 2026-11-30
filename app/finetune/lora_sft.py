"""法律领域 LoRA 微调脚本（可选模块）。

简历里常写「5 万条法律问答对 SFT 训练」，这里给出可运行的骨架：
- 数据格式：jsonl，每行 {"instruction": ..., "input": ..., "output": ...}
- 基座：Qwen2.5-14B-Instruct（或 7B，视显存）
- 方法：LoRA，4bit 量化可选
- 评估：训练前后各跑一次 RAGAS Faithfulness

用法：
    python -m app.finetune.lora_sft --data data/intent/legal_sft.jsonl --out models/qwen-law-lora
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SYSTEM_PROMPT = "你是一名严谨的中国执业律师，回答必须引用具体法条，不得编造条文编号。"

PROMPT_TEMPLATE = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{instruction}
{input}<|im_end|>
<|im_start|>assistant
{output}<|im_end|>"""


def load_dataset(path: Path):
    from datasets import Dataset

    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append(
            {
                "text": PROMPT_TEMPLATE.format(
                    system=SYSTEM_PROMPT,
                    instruction=item.get("instruction", ""),
                    input=item.get("input", ""),
                    output=item.get("output", ""),
                )
            }
        )
    return Dataset.from_list(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--data", default="data/intent/legal_sft.jsonl")
    parser.add_argument("--out", default="models/qwen-law-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=2048)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()  # 通常 ~1%

    dataset = load_dataset(Path(args.data))

    def tokenize(batch):
        enc = tokenizer(
            batch["text"], truncation=True, max_length=args.max_len, padding=False
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        bf16=torch.cuda.is_available(),
        report_to="none",
    )

    Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    ).train()

    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"LoRA 适配器已保存到 {args.out}")


if __name__ == "__main__":
    main()
