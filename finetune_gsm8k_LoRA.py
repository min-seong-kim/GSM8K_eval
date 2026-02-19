'''finetune_gsm8k_LoRA_fixed.py
개선된 LoRA fine-tuning - Catastrophic Forgetting 방지 및 적절한 하이퍼파라미터 적용

주요 개선사항:
1. Chat template 완전 적용 (assistant turn 포함)
2. 적절한 learning rate (2e-4)
3. Evaluation 활성화로 모니터링
4. Gradient checkpointing 비활성화 (LoRA는 메모리 효율적이므로 불필요)
5. Early stopping 고려

Example:
python finetune_gsm8k_LoRA_fixed.py \
  --num_train_samples 7473 \
  --num_eval_samples 100 \
  --batch_size 2 \
  --grad_accum 4 \
  --epochs 1 \
  --learning_rate 1e-5 \
  --lora_r 32 \
  --lora_alpha 64 \
  --max_length 512 \
  --output_dir ./gsm8k_llama3_lora_fixed \
  --bf16
'''

import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel


def parse_args():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--dataset_name", type=str, default="openai/gsm8k")
    p.add_argument("--dataset_subset", type=str, default="main")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--eval_split", type=str, default="test")
    p.add_argument("--num_train_samples", type=int, default=-1)
    p.add_argument("--num_eval_samples", type=int, default=500)  # 평가 활성화!
    p.add_argument("--seed", type=int, default=42)

    # model
    p.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-3.2-3B-Instruct")

    # LoRA arguments
    p.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    p.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    p.add_argument("--lora_dropout", type=float, default=0.05)

    # training - 개선된 하이퍼파라미터
    p.add_argument("--batch_size", type=int, default=4)  # 증가
    p.add_argument("--eval_batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=2)  # 감소 (total batch=8)
    p.add_argument("--epochs", type=int, default=2)  # 감소 (overfitting 방지)
    p.add_argument("--learning_rate", type=float, default=1e-5)  # 적절한 LR
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)  # 감소
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # seq
    p.add_argument("--max_length", type=int, default=512)

    # memory/speed knobs
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")  # LoRA는 보통 불필요

    # logging/saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=0)  # best 2개만 저장
    p.add_argument("--eval_steps", type=int, default=250)
    p.add_argument("--report_to", type=str, default="none")
    p.add_argument("--num_workers", type=int, default=4)
    
    # early stopping
    p.add_argument("--load_best_model_at_end", action="store_true", default=True)
    p.add_argument("--metric_for_best_model", type=str, default="eval_loss")

    return p.parse_args()


def _select_first_n(ds, n: int):
    if n is None or n <= 0:
        return ds
    n = min(n, len(ds))
    return ds.select(range(n))


def build_full_conversation(question: str, answer: str, tokenizer) -> str:
    """
    완전한 conversation을 chat template으로 구성
    질문과 답변을 모두 포함한 messages를 만들어서 전체를 template화
    """
    messages = [
        {
            "role": "system",
            "content": "You are a helpful math assistant. Solve problems step-by-step and provide the final answer after ####."
        },
        {
            "role": "user",
            "content": question.strip()
        },
        {
            "role": "assistant",
            "content": answer.strip()
        }
    ]
    
    # 전체 conversation을 template화
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False  # assistant 답변이 이미 있으므로
    )
    return full_text


def tokenize_sft_example_fixed(question: str, answer: str, tokenizer, max_length: int) -> Dict[str, List[int]]:
    """
    개선된 토큰화 방법:
    1. 전체 대화를 chat template으로 구성
    2. 질문 부분만 -100으로 마스킹하여 답변만 학습
    """
    # 전체 conversation 생성
    full_text = build_full_conversation(question, answer, tokenizer)
    
    # 질문 부분만 생성 (마스킹 위치 파악용)
    prompt_only_messages = [
        {
            "role": "system",
            "content": "You are a helpful math assistant. Solve problems step-by-step and provide the final answer after ####."
        },
        {
            "role": "user",
            "content": question.strip()
        }
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_only_messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 전체 토큰화
    full_encoded = tokenizer(
        full_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    
    # 프롬프트 부분 토큰화
    prompt_encoded = tokenizer(
        prompt_text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    
    input_ids = full_encoded["input_ids"]
    attention_mask = full_encoded["attention_mask"]
    
    # 프롬프트 길이만큼 -100으로 마스킹
    prompt_len = len(prompt_encoded["input_ids"])
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


@dataclass
class DataCollatorForCausalLMWithPadding:
    tokenizer: AutoTokenizer

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        input_ids, attention_mask, labels = [], [], []
        for f in features:
            l = len(f["input_ids"])
            pad_len = max_len - l
            input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(f["attention_mask"] + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no eos_token_id; cannot set pad token.")
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)
    
    # Base Model Load
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, torch_dtype=dtype)

    # Gradient Checkpointing (LoRA는 보통 불필요하지만 옵션으로 제공)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False

    # LoRA Configuration
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Dataset
    train_ds = load_dataset(args.dataset_name, args.dataset_subset, split=args.train_split)
    train_ds = _select_first_n(train_ds, args.num_train_samples)

    eval_ds = None
    if args.num_eval_samples and args.num_eval_samples > 0:
        eval_ds = load_dataset(args.dataset_name, args.dataset_subset, split=args.eval_split)
        eval_ds = _select_first_n(eval_ds, args.num_eval_samples)

    def preprocess(ex):
        return tokenize_sft_example_fixed(ex["question"], ex["answer"], tokenizer, args.max_length)

    train_tok = train_ds.map(
        preprocess,
        remove_columns=train_ds.column_names,
        num_proc=max(1, args.num_workers),
        desc="Tokenizing train",
    )

    eval_tok = None
    if eval_ds is not None:
        eval_tok = eval_ds.map(
            preprocess,
            remove_columns=eval_ds.column_names,
            num_proc=max(1, args.num_workers),
            desc="Tokenizing eval",
        )

    data_collator = DataCollatorForCausalLMWithPadding(tokenizer)

    do_eval = eval_tok is not None
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        
        # Checkpoint Strategy - 중간 체크포인트 저장 안함
        save_strategy="no",
        load_best_model_at_end=False,
        
        eval_strategy=("steps" if do_eval else "no"),
        eval_steps=(args.eval_steps if do_eval else None),
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=args.report_to,
        remove_unused_columns=False,
        
        # Optimizer
        optim="adamw_torch",  # LoRA는 8bit 불필요
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok if do_eval else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("\n" + "="*50)
    print("Training Configuration:")
    print(f"  Total training samples: {len(train_tok)}")
    print(f"  Total eval samples: {len(eval_tok) if eval_tok else 0}")
    print(f"  Batch size per device: {args.batch_size}")
    print(f"  Gradient accumulation: {args.grad_accum}")
    print(f"  Effective batch size: {args.batch_size * args.grad_accum}")
    print(f"  Total optimization steps: {len(train_tok) // (args.batch_size * args.grad_accum) * args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print("="*50 + "\n")

    trainer.train()
    
    # LoRA 어댑터를 베이스 모델과 합쳐서 저장
    print("\nMerging LoRA adapters with base model...")
    if isinstance(model, PeftModel):
        model = model.merge_and_unload()
    
    # 최종 모델 저장
    print(f"Saving final model to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print("\n✅ Training completed successfully!")


if __name__ == "__main__":
    main()
