'''finetune_gsm8k.py
Full fine-tuning (no LoRA) + AdamW 8-bit optimizer state (bitsandbytes) for memory reduction.
Dataset: openai/gsm8k (subset=main, split=train), fields: question, answer

Example:
python finetune_gsm8k_SFT.py \
  --num_train_samples 7473 \
  --num_eval_samples 0 \
  --batch_size 2 \
  --grad_accum 4 \
  --epochs 3 \
  --learning_rate 1e-5 \
  --max_length 512 \
  --output_dir ./gsm8k_llama3_plain_fullft \
  --bf16 \
  --gradient_checkpointing

'''


import argparse
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--dataset_name", type=str, default="openai/gsm8k")
    p.add_argument("--dataset_subset", type=str, default="main")
    p.add_argument("--train_split", type=str, default="train")
    p.add_argument("--eval_split", type=str, default="test")
    p.add_argument("--num_train_samples", type=int, default=-1)
    p.add_argument("--num_eval_samples", type=int, default=100)  # 평가 활성화
    p.add_argument("--seed", type=int, default=42)

    # model
    p.add_argument("--model_name_or_path", type=str, default="meta-llama/Llama-3.2-3B")

    # training
    p.add_argument("--batch_size", type=int, default=2)              # per-device
    p.add_argument("--eval_batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--learning_rate", type=float, default=1e-5)  # Instruct 모델은 더 낮은 LR
    p.add_argument("--weight_decay", type=float, default=0.01)  # 약간의 regularization
    p.add_argument("--warmup_ratio", type=float, default=0.1)  # 더 많은 warmup
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # seq
    p.add_argument("--max_length", type=int, default=512)

    # memory/speed knobs
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--gradient_checkpointing", action="store_true")

    # logging/saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=0)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--report_to", type=str, default="none")
    p.add_argument("--num_workers", type=int, default=4)

    return p.parse_args()


def _select_first_n(ds, n: int):
    if n is None or n <= 0:
        return ds
    n = min(n, len(ds))
    return ds.select(range(n))


def build_chat_prompt(question: str, tokenizer) -> str:
    """베이스 모델용 프롬프트 빌딩"""
    system_msg = "You are a helpful assistant that solves math problems step by step. Always show your reasoning and provide the final numerical answer after ####."
    user_msg = f"Solve this problem step by step:\n\n{question.strip()}"
    prompt = f"{system_msg}\n\nUser: {user_msg}\n\nAssistant:"
    return prompt


def tokenize_sft_example(prompt_text: str, answer_text: str, tokenizer, max_length: int) -> Dict[str, List[int]]:
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )["input_ids"]

    # Ensure room for answer
    remain = max(1, max_length - len(prompt_ids))
    answer_ids = tokenizer(
        answer_text,
        add_special_tokens=False,
        truncation=True,
        max_length=remain,
    )["input_ids"]

    # Add EOS if possible and fits
    if tokenizer.eos_token_id is not None and (len(answer_ids) == 0 or answer_ids[-1] != tokenizer.eos_token_id):
        if len(prompt_ids) + len(answer_ids) < max_length:
            answer_ids = answer_ids + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + answer_ids)[:max_length]
    attention_mask = [1] * len(input_ids)

    # Loss only on answer tokens
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def setup_logging(output_dir: str) -> logging.Logger:
    """로깅 설정: 파일과 콘솔에 모두 출력"""
    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join("logs", f"finetune_gsm8k_{timestamp}.log")
    
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # 파일 핸들러
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 콘솔 핸들러
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 포맷터
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    logger.info(f"Logging started. Log file: {log_file}")
    return logger


class LoggingCallback(TrainerCallback):
    """훈련 과정을 로깅하는 콜백"""
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def on_train_begin(self, args, state, control, **kwargs):
        self.logger.info("=" * 50)
        self.logger.info("Training started!")
        self.logger.info(f"Output directory: {args.output_dir}")
        self.logger.info(f"Total epochs: {args.num_train_epochs}")
        self.logger.info(f"Per device batch size: {args.per_device_train_batch_size}")
        self.logger.info(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        self.logger.info(f"Learning rate: {args.learning_rate}")
        self.logger.info("=" * 50)
    
    def on_epoch_begin(self, args, state, control, **kwargs):
        self.logger.info(f"\nEpoch {state.epoch + 1}/{int(args.num_train_epochs)} started")
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            loss = logs.get('loss')
            learning_rate = logs.get('learning_rate')
            if loss is not None:
                self.logger.info(
                    f"Step {state.global_step}: loss={loss:.4f}"
                    + (f", lr={learning_rate:.2e}" if learning_rate is not None else "")
                )
            
            if 'eval_loss' in logs:
                self.logger.info(f"Eval - loss={logs['eval_loss']:.4f}")
    
    def on_epoch_end(self, args, state, control, **kwargs):
        self.logger.info(f"Epoch {state.epoch + 1}/{int(args.num_train_epochs)} completed")
    
    def on_train_end(self, args, state, control, **kwargs):
        self.logger.info("=" * 50)
        self.logger.info(f"Training completed!")
        self.logger.info(f"Total training steps: {state.global_step}")
        self.logger.info(f"Model saved to: {args.output_dir}")
        self.logger.info("=" * 50)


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
    
    # 로깅 설정
    logger = setup_logging(args.output_dir)
    logger.info(f"Model: {args.model_name_or_path}")
    logger.info(f"Dataset: {args.dataset_name} (subset={args.dataset_subset})")
    logger.info(f"Training samples: {args.num_train_samples if args.num_train_samples > 0 else 'all'}")
    logger.info(f"Eval samples: {args.num_eval_samples}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)
    if tokenizer.pad_token_id is None:
        # Llama 계열은 pad가 없는 경우가 흔하므로 eos를 pad로 사용
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has no eos_token_id; cannot set pad token.")
        tokenizer.pad_token = tokenizer.eos_token

    # Full FT: 모델 가중치는 fp16/bf16로. (optimizer state만 8-bit)
    dtype = torch.bfloat16 if args.bf16 else (torch.float16 if args.fp16 else None)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, dtype=dtype)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # dataset
    train_ds = load_dataset(args.dataset_name, args.dataset_subset, split=args.train_split)
    train_ds = _select_first_n(train_ds, args.num_train_samples)

    eval_ds = None
    if args.num_eval_samples and args.num_eval_samples > 0:
        eval_ds = load_dataset(args.dataset_name, args.dataset_subset, split=args.eval_split)
        eval_ds = _select_first_n(eval_ds, args.num_eval_samples)

    def preprocess(ex):
        prompt = build_chat_prompt(ex["question"], tokenizer)
        answer = ex["answer"]
        return tokenize_sft_example(prompt, answer, tokenizer, args.max_length)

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
        save_strategy="no",  # 중간 체크포인트 저장 안함
        eval_strategy=("steps" if do_eval else "no"),
        eval_steps=(args.eval_steps if do_eval else None),
        bf16=args.bf16,
        fp16=args.fp16,
        report_to=args.report_to,
        remove_unused_columns=False,

        # 핵심: AdamW 8-bit (bitsandbytes)
        # Transformers는 아래 optim 문자열을 통해 bnb 8-bit optimizer를 지원한다.
        optim="adamw_bnb_8bit",
    )

    # 로깅 콜백 추가
    logging_callback = LoggingCallback(logger)
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok if do_eval else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
        callbacks=[logging_callback],
    )

    logger.info("Starting training...")
    trainer.train()
    logger.info("Training finished! Saving model...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"Model and tokenizer saved to {args.output_dir}")


if __name__ == "__main__":
    main()
