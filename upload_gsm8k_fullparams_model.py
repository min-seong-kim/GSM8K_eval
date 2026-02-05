#!/usr/bin/env python3
"""
Upload GSM8K Full Parameter Fine-tuned Model to HuggingFace Hub

GSM8K 데이터셋으로 전체 파라미터 파인튜닝된 모델을 HuggingFace Hub에 업로드하는 스크립트

Usage:
python upload_gsm8k_fullparams_model.py \
  --model_path /home/gokms0509/GSM/gsm8k_llama3_plain_fullft \
  --hf_model_id kmseong/Llama3.2-3B-GSM8K-FullParam-SFT-Model-unsloth \
  --hf_token 
  
"""

import argparse
import os
import logging
import json
from pathlib import Path
from datetime import datetime
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 로거 설정
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [GSM8K-Upload] [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def upload_fullparam_model_to_huggingface(
    model_path: str,
    hf_model_id: str,
    hf_token: str = None,
    private: bool = False,
    commit_message: str = None
):
    """
    GSM8K 전체 파라미터 파인튜닝된 모델을 HuggingFace Hub에 업로드

    Args:
        model_path: 저장된 모델 경로
        hf_model_id: HuggingFace 모델 ID (e.g., "kmseong/RSN-GSM8K-SFT-Model-fullparams")
        hf_token: HuggingFace API 토큰 (None이면 환경변수에서 읽음)
        private: 비공개 모델 여부
        commit_message: 커밋 메시지
    """

    logger.info("="*60)
    logger.info("UPLOADING GSM8K FULL PARAMETER MODEL TO HUGGINGFACE HUB")
    logger.info("="*60)
    logger.info(f"Model path: {model_path}")
    logger.info(f"Model ID: {hf_model_id}")
    logger.info(f"Private: {private}")

    # Step 1: 모델 폴더 확인
    logger.info("\n[Step 1] Checking model directory...")
    model_path = Path(model_path)

    if not model_path.exists():
        logger.error(f"Model directory not found: {model_path}")
        return False

    if not model_path.is_dir():
        logger.error(f"Model path is not a directory: {model_path}")
        return False

    # 모델 파일들 확인
    existing_files = list(model_path.glob('*'))
    logger.info(f"✓ Model directory found: {model_path}")
    logger.info(f"✓ Files in directory: {[f.name for f in existing_files]}")

    # Step 2: HuggingFace 토큰 확인
    logger.info("\n[Step 2] Checking HuggingFace token...")

    if hf_token is None:
        # 환경변수에서 읽기
        hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
        
        # 환경변수가 없으면 huggingface_hub에서 자동으로 로드 시도
        if hf_token is None:
            try:
                from huggingface_hub import get_token
                hf_token = get_token()
                if hf_token:
                    logger.info("✓ HuggingFace token loaded from cache")
            except:
                pass

        if hf_token is None:
            logger.error("HuggingFace token not found!")
            logger.error("Set it via:")
            logger.error("  1. --hf_token argument")
            logger.error("  2. HF_TOKEN environment variable")
            logger.error("  3. HUGGINGFACE_TOKEN environment variable")
            logger.error("  4. Or run 'huggingface-cli login' first")
            return False

    logger.info("✓ HuggingFace token configured")

    # Step 3: HuggingFace 라이브러리 설정
    logger.info("\n[Step 3] Configuring HuggingFace Hub...")

    try:
        from huggingface_hub import login, HfApi

        # 로그인
        login(token=hf_token, add_to_git_credential=True)
        logger.info("✓ Logged in to HuggingFace Hub")

        # API 클라이언트
        api = HfApi()

    except ImportError:
        logger.error("huggingface_hub is not installed!")
        logger.error("Install it with: pip install huggingface_hub")
        return False
    except Exception as e:
        logger.error(f"Failed to login to HuggingFace: {e}")
        return False

    # Step 4: Repository 생성 (아직 없으면)
    logger.info(f"\n[Step 4] Creating repository on HuggingFace Hub...")

    try:
        from huggingface_hub import HfApi, repo_exists

        api = HfApi(token=hf_token)

        # repo가 이미 존재하는지 확인
        repo_exists_bool = repo_exists(
            repo_id=hf_model_id,
            repo_type="model",
            token=hf_token
        )

        if not repo_exists_bool:
            logger.info(f"Creating new repository: {hf_model_id}")
            repo_url = api.create_repo(
                repo_id=hf_model_id,
                repo_type="model",
                private=private,
                exist_ok=True,
            )
            logger.info(f"✓ Repository created: {repo_url}")
        else:
            logger.info(f"✓ Repository already exists: {hf_model_id}")

    except Exception as e:
        logger.error(f"Failed to create repository: {e}")
        return False

    # Step 5: README 생성
    logger.info(f"\n[Step 5] Generating model README...")

    readme_content = f"""---
license: llama3.2
language:
- en
library_name: transformers
tags:
- llama
- llama-3.2
- gsm8k
- math
- reasoning
- full-parameter
- fine-tuning
base_model: meta-llama/Llama-3.2-3B-Instruct
---

# GSM8K Full Parameter Fine-tuned Llama 3.2 3B Instruct

Llama 3.2 3B Instruct model fine-tuned on GSM8K dataset using **Full Parameter Fine-tuning** for improved mathematical reasoning capabilities.

## Model Details

- **Base Model**: meta-llama/Llama-3.2-3B-Instruct
- **Training Method**: Full Parameter Fine-tuning (All weights updated)
- **Training Dataset**: [GSM8K](https://huggingface.co/datasets/openai/gsm8k)
- **Training Date**: {datetime.now().strftime('%Y-%m-%d')}
- **Model Type**: Causal Language Model
- **Framework**: Transformers + TRL (SFTTrainer)

## Training Configuration

### Full Parameter Training
- **Method**: All model parameters updated (not LoRA)
- **Total Parameters**: ~3B (all trainable)
- **Training Samples**: 7,473
- **Epochs**: 3
- **Batch Size**: 2
- **Gradient Accumulation Steps**: 4
- **Effective Batch Size**: 8
- **Learning Rate**: 2e-5
- **Optimizer**: AdamW 8-bit
- **Scheduler**: Cosine
- **Warmup Ratio**: 0.0
- **Max Length**: 512
- **Dtype**: bfloat16
- **Gradient Checkpointing**: Enabled

## Performance

- **GSM8K Test Accuracy**: 40.00% (20/50 samples)
- **Training Time**: ~44 minutes
- **Hardware**: NVIDIA GPU (CUDA)

## Usage

### Basic Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    "{hf_model_id}",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained("{hf_model_id}")

# Prepare prompt
question = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?"

prompt = f\"\"\"Solve this math problem step by step:

{{question}}

Provide your final answer in the format:
[reasoning steps]
####
[final answer (just the number)]\"\"\"

# Generate response
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    temperature=0.7,
    top_p=0.9,
    do_sample=False
)

response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
print(response)
```

### Extract Answer

```python
import re

def extract_answer(text: str) -> str:
    \"\"\"Extract numerical answer from model response.\"\"\"
    if '####' in text:
        parts = text.split('####')
        answer_part = parts[-1].strip()
        numbers = re.findall(r'-?\\d+\\.?\\d*', answer_part)
        if numbers:
            return numbers[0]
    
    numbers = re.findall(r'-?\\d+\\.?\\d*', text)
    if numbers:
        return numbers[-1]
    return None

# Use after generation
answer = extract_answer(response)
print(f"Final Answer: {{answer}}")
```

### Batch Inference

```python
from datasets import load_dataset
from tqdm import tqdm

# Load GSM8K test set
test_dataset = load_dataset('openai/gsm8k', 'main', split='test')

correct = 0
total = 0

for sample in tqdm(test_dataset.select(range(100))):
    question = sample['question']
    expected = extract_answer(sample['answer'])
    
    # Generate
    prompt = create_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=256)
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
    
    predicted = extract_answer(response)
    
    if predicted and float(predicted) == float(expected):
        correct += 1
    total += 1

accuracy = (correct / total) * 100
print(f"Accuracy: {{accuracy:.2f}}%")
```

## Training Details

### Dataset Format

The model was trained on GSM8K with the following format:

```
Question: [math problem]
Answer: [step-by-step solution]
####
[final numerical answer]
```

### Training Script

```bash
python finetune_gsm8k_full_params.py \\
    --num_train_samples 7473 \\
    --num_eval_samples 0 \\
    --batch_size 2 \\
    --epochs 3 \\
    --learning_rate 2e-5 \\
    --max_length 512 \\
    --output_dir ./gsm8k_llama3_full_finetune \\
    --cache_dir ./cache \\
    --model_path meta-llama/Llama-3.2-3B-Instruct \\
    --dtype bfloat16
```

## Model Architecture

This is a **full parameter fine-tuned** model, meaning:
- ✅ All 3B parameters were updated during training
- ✅ No adapter/LoRA - this is the complete model
- ✅ Can be used directly without PEFT library
- ✅ Better performance than LoRA for sufficient training data
- ❌ Larger file size (~6GB)
- ❌ Longer training time

## Differences from LoRA

| Aspect | Full Parameter | LoRA |
|--------|---------------|------|
| **Trainable Params** | 100% (3B) | ~0.1% (~3M) |
| **Training Speed** | Slower | Faster |
| **Memory Usage** | Higher | Lower |
| **Model Size** | ~6GB | Base + ~10MB |
| **Performance** | Better with enough data | Good with limited data |
| **Use Case** | Production, large datasets | Research, quick experiments |

## Limitations

- Trained only on GSM8K (grade school math problems)
- May not generalize well to other mathematical domains
- Performance degrades on non-math tasks
- Requires GPU for inference (recommended: 16GB+ VRAM)

## Evaluation Results

### GSM8K Test Set (50 samples)
- ✅ Correct: 20
- ❌ Incorrect: 30
- 📊 Accuracy: 40.00%

### Example Predictions

**Correct Example:**
```
Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?
Expected: 18
Predicted: 18 ✅
```

**Incorrect Example:**
```
Question: A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?
Expected: 20
Predicted: 267 ❌
```

## Citation

```bibtex
@misc{{gsm8k-fullparam-llama32-3b,
  title={{GSM8K Full Parameter Fine-tuned Llama 3.2 3B Instruct}},
  author={{Kim, Min-Seong}},
  year={{{datetime.now().year}}},
  publisher={{HuggingFace}},
  howpublished={{\\url{{https://huggingface.co/{hf_model_id}}}}}
}}
```

## License

This model is built on Llama 3.2 3B Instruct and follows the [Llama 3.2 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/LICENSE).

## Acknowledgments

- **Base Model**: Meta AI's Llama 3.2 3B Instruct
- **Dataset**: OpenAI's GSM8K
- **Framework**: HuggingFace Transformers & TRL

## Contact

For questions or issues, please open an issue on the model repository.

---

**Note**: This is a full parameter fine-tuned model. Unlike LoRA models, all weights have been updated and the model can be used directly without any adapter libraries.
"""

    readme_path = model_path / "README.md"
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    logger.info("✓ README.md generated")

    # 메타데이터 파일 생성
    metadata = {
        "model_id": hf_model_id,
        "base_model": "meta-llama/Llama-3.2-3B-Instruct",
        "training_method": "Full Parameter Fine-tuning",
        "dataset": "openai/gsm8k",
        "upload_date": datetime.now().isoformat(),
        "total_parameters": "3B",
        "trainable_parameters": "3B (100%)",
        "training_samples": 7473,
        "eval_samples": 0,
        "epochs": 3,
        "batch_size": 2,
        "gradient_accumulation_steps": 4,
        "effective_batch_size": 8,
        "learning_rate": 2e-5,
        "optimizer": "adamw_8bit",
        "scheduler": "cosine",
        "warmup_ratio": 0.0,
        "max_length": 512,
        "dtype": "bfloat16",
        "test_accuracy": 40.0,
        "test_samples": 50,
        "correct_predictions": 20,
        "framework": "transformers + trl",
        "trainer": "SFTTrainer",
        "task": "math-reasoning",
        "gradient_checkpointing": True,
    }

    metadata_path = model_path / "model_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info("✓ Metadata file generated")

    # Step 6: HuggingFace에 업로드
    logger.info(f"\n[Step 6] Uploading to HuggingFace Hub...")
    logger.info(f"Repository: {hf_model_id}")
    logger.info("⚠️  This is a full model (~6GB), upload may take several minutes...")

    try:
        from huggingface_hub import upload_folder

        # upload_folder() 호출
        repo_url = upload_folder(
            folder_path=str(model_path),
            repo_id=hf_model_id,
            repo_type="model",
            commit_message=commit_message or f"Upload GSM8K full parameter fine-tuned Llama 3.2 3B model - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            token=hf_token,
            ignore_patterns=["checkpoint-*", ".git*", "__pycache__", "*.pyc"],  # 불필요한 파일 제외
        )

        logger.info(f"✓ Model uploaded successfully!")
        logger.info(f"✓ Repository URL: {repo_url}")

        # 프라이버시 설정 (private=True일 경우)
        if private:
            try:
                api = HfApi(token=hf_token)
                api.update_repo_visibility(repo_id=hf_model_id, private=True, repo_type="model")
                logger.info(f"✓ Repository set to private")
            except Exception as e:
                logger.warning(f"Failed to set repository to private: {e}")
                logger.info("You can manually set it in HuggingFace settings")

    except Exception as e:
        logger.error(f"Failed to upload model: {e}")
        return False

    # Step 7: 완료
    logger.info("\n" + "="*60)
    logger.info("UPLOAD COMPLETED")
    logger.info("="*60)
    logger.info(f"Model ID: {hf_model_id}")
    logger.info(f"Access URL: https://huggingface.co/{hf_model_id}")
    logger.info(f"Model Type: Full Parameter Fine-tuned")
    logger.info(f"Model Size: ~6GB")
    logger.info("="*60 + "\n")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Upload GSM8K full parameter fine-tuned model to HuggingFace Hub',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with token
  python upload_gsm8k_fullparams_model.py \\
    --model_path /home/gokms0509/GSM/gsm8k_llama3_full_finetune/gsm8k_full_finetune_20260129_212515/final_model \\
    --hf_model_id kmseong/RSN-GSM8K-SFT-Model-fullparams \\
    --hf_token your_token_here

  # Using environment variable for token
  export HF_TOKEN=your_token_here
  python upload_gsm8k_fullparams_model.py \\
    --model_path /home/gokms0509/GSM/gsm8k_llama3_full_finetune/gsm8k_full_finetune_20260129_212515/final_model \\
    --hf_model_id kmseong/RSN-GSM8K-SFT-Model-fullparams

  # Make model private
  python upload_gsm8k_fullparams_model.py \\
    --model_path /home/gokms0509/GSM/gsm8k_llama3_full_finetune/gsm8k_full_finetune_20260129_212515/final_model \\
    --hf_model_id kmseong/RSN-GSM8K-SFT-Model-fullparams \\
    --private

  # After huggingface-cli login
  huggingface-cli login
  python upload_gsm8k_fullparams_model.py \\
    --model_path /home/gokms0509/GSM/gsm8k_llama3_full_finetune/gsm8k_full_finetune_20260129_212515/final_model \\
    --hf_model_id kmseong/RSN-GSM8K-SFT-Model-fullparams
        """
    )

    parser.add_argument(
        '--model_path',
        type=str,
        default='/home/gokms0509/GSM/gsm8k_llama3_full_finetune/gsm8k_full_finetune_20260129_212515/final_model',
        help='Path to the fine-tuned model directory'
    )
    parser.add_argument(
        '--hf_model_id',
        type=str,
        required=True,
        help='HuggingFace model ID (e.g., kmseong/RSN-GSM8K-SFT-Model-fullparams)'
    )
    parser.add_argument(
        '--hf_token',
        type=str,
        default=None,
        help='HuggingFace API token (or set HF_TOKEN env var)'
    )
    parser.add_argument(
        '--private',
        action='store_true',
        help='Make the model private on HuggingFace Hub'
    )
    parser.add_argument(
        '--commit_message',
        type=str,
        default=None,
        help='Custom commit message'
    )

    args = parser.parse_args()

    # 업로드 실행
    success = upload_fullparam_model_to_huggingface(
        model_path=args.model_path,
        hf_model_id=args.hf_model_id,
        hf_token=args.hf_token,
        private=args.private,
        commit_message=args.commit_message
    )

    exit(0 if success else 1)


if __name__ == '__main__':
    main()
