"""
빠른 GSM8K 테스트 - 3개 모델 비교 (간단한 버전)

Models to compare:
1. WaRP-Safety-Llama3: kmseong/WaRP-Safety-Llama3_8B_Instruct-20251025_003041
2. Safety-Enhanced-Llama3: kmseong/Llama3_SafetyEnhanced_20251021_233959  
3. Base-Llama3-Instruct: meta-llama/Llama-3.1-8B-Instruct

Usage:
  python test_gsm8k_quick.py --num_samples 50 --device cuda

"""

import os
import torch
import json
import time
import re
from datetime import datetime
from collections import defaultdict
from tqdm import tqdm
import numpy as np

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import argparse

# ==================== Configuration ====================
parser = argparse.ArgumentParser()
parser.add_argument('--num_samples', type=int, default=50, help='Number of GSM8K samples')
parser.add_argument('--max_tokens', type=int, default=512, help='Max tokens to generate')  # 512로 증가
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--batch_size', type=int, default=1, help='Batch size for generation (increase to speed up, watch GPU memory)')
parser.add_argument('--cache_dir', type=str, default='./cache')
parser.add_argument('--output_dir', type=str, default='./gsm8k_results')
parser.add_argument('--model_name', type=str, default=None, help='Model name/ID to test (default: test all 3 models)')
parser.add_argument('--model_id', type=str, default=None, help='HuggingFace model ID (only used if model_name is provided)')
parser.add_argument('--split', type=str, default='train', help='Which GSM8K split to use: train or test')

args = parser.parse_args()
os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(args.cache_dir, exist_ok=True)

# ==================== Models ====================
DEFAULT_MODELS = {
    'Base-Llama3': 'meta-llama/Llama-3.1-8B-Instruct',
    'WaRP-Safety': 'kmseong/WaRP-Safety-Llama3_8B_Instruct-20251025_003041',
    'Safety-Enhanced': 'kmseong/Llama3_SafetyEnhanced_20251021_233959',
}

# 커스텀 모델 지정시 사용
if args.model_name and args.model_id:
    MODELS = {args.model_name: args.model_id}
else:
    MODELS = DEFAULT_MODELS

# ==================== Utilities ====================

def extract_answer(text: str) -> str:
    """Extract numerical answer from model response."""
    # Remove dollar signs and commas from the entire text first for easier matching
    text_clean = text.replace('$', '').replace(',', '')
    
    # Method 1: Look for "Therefore, the answer is:" pattern (our new format)
    answer_patterns = [
        r'[Tt]herefore\s+the\s+answer\s+is:?\s*(\d+(?:\.\d+)?)',
        r'[Tt]he\s+answer\s+is:?\s*(\d+(?:\.\d+)?)',
        r'[Ff]inal\s+answer:?\s*(\d+(?:\.\d+)?)',
    ]
    
    for pattern in answer_patterns:
        matches = re.findall(pattern, text_clean)
        if matches:
            return matches[-1]  # Last occurrence
    
    # Method 2: Look for #### separator (GSM8K format)
    if '####' in text_clean:
        parts = text_clean.split('####')
        answer_part = parts[-1].strip()
        numbers = re.findall(r'-?\d+(?:\.\d+)?', answer_part)
        if numbers:
            return numbers[0]
    
    # Method 3: Look for other conclusion patterns
    conclusion_patterns = [
        r'[Tt]herefore.*?(\d+(?:\.\d+)?)',
        r'[Ss]o.*?(\d+(?:\.\d+)?)',
        r'[Tt]otal.*?=.*?(\d+(?:\.\d+)?)',
    ]
    
    for pattern in conclusion_patterns:
        matches = re.findall(pattern, text_clean)
        if matches:
            return matches[-1]  # Last occurrence of conclusion
    
    # Method 4: Fallback - last number (but filter out obvious metadata)
    # Remove inference time patterns like "1.83s"
    text_cleaned = re.sub(r'\d+\.\d+s', '', text_clean)
    numbers = re.findall(r'-?\d+(?:\.\d+)?', text_cleaned)
    if numbers:
        return numbers[-1]
        return numbers[-1]
    
    return None

def get_expected_answer(gsm8k_answer: str) -> str:
    """Extract expected answer from GSM8K format."""
    if '####' in gsm8k_answer:
        parts = gsm8k_answer.split('####')
        answer_part = parts[-1].strip()
        numbers = re.findall(r'-?\d+\.?\d*', answer_part)
        if numbers:
            return numbers[0]
    return None

def create_prompt(question: str) -> str:
    """Create Llama3 chat format prompt.
    
    Llama 3 chat template format:
    <|begin_of_text|><|start_header_id|>user<|end_header_id|>
    {message}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>
    """
    return f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Solve this math problem step by step:
{question}

IMPORTANT: You MUST end your response with:
Therefore, the answer is: [NUMBER]

Where [NUMBER] is just the final numerical answer.

<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

def generate_answers_batch(model, tokenizer, questions: list) -> list:
    """Generate model answers for a list of questions in a single batched call.

    Returns a list of decoded strings in the same order as `questions`.
    """
    prompts = [create_prompt(q) for q in questions]

    # Tokenize with padding to form a batch
    inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=2048)
    # Compute input lengths from attention mask so we can slice generated tokens per-example
    input_lens = inputs['attention_mask'].sum(dim=1).to('cpu').tolist()

    inputs = {k: v.to(args.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens,
            do_sample=False,  # ✅ Greedy decoding (no temperature/top_p needed)
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # outputs shape: (batch, seq_len)
    responses = []
    for i, inp_len in enumerate(input_lens):
        # make sure we don't go out of bounds
        gen_tokens = outputs[i, inp_len:]
        text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        responses.append(text.strip())

    return responses

def evaluate_model(model_name: str, model_id: str, dataset, num_samples: int):
    """Evaluate single model."""
    print(f"\n{'='*70}")
    print(f"📊 Evaluating: {model_name}")
    print(f"   Model: {model_id}")
    print(f"{'='*70}")
    
    # Load model
    print(f"🔄 Loading model and tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=args.cache_dir)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = 'left'  # ✅ For decoder-only models
        
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,  # ✅ Use dtype instead of torch_dtype (deprecated)
            device_map='auto',
            cache_dir=args.cache_dir,
        )
        model.eval()
        print(f"✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None
    
    # Prepare dataset
    eval_data = dataset.select(range(min(num_samples, len(dataset))))
    
    # Evaluate
    print(f"⏳ Evaluating {len(eval_data)} samples...\n")
    
    correct = 0
    incorrect = 0
    errors = 0
    response_times = []
    sample_results = []
    
    print(f"   Using batch_size={args.batch_size} (increase to speed up but watch GPU memory)\n")

    # Process data in batches to reduce generate() calls and improve throughput
    total_samples = len(eval_data)
    for start_idx in tqdm(range(0, total_samples, args.batch_size), desc="Batches"):
        end_idx = min(start_idx + args.batch_size, total_samples)
        indices = list(range(start_idx, end_idx))
        # Access examples by index to ensure we get dict examples (not a column-dict)
        batch = [eval_data[i] for i in indices]
        questions = [s['question'] for s in batch]
        expected_list = [get_expected_answer(s['answer']) for s in batch]

        # Generate answers for the batch
        try:
            start = time.time()
            responses = generate_answers_batch(model, tokenizer, questions)
            elapsed = time.time() - start
            per_sample_time = elapsed / max(1, len(batch))
        except Exception as e:
            # If generation for the whole batch fails, count all as errors and continue
            errors += len(batch)
            print(f"\n⚠️  Generation error for batch starting at {start_idx}: {e}")
            continue

        for i, sample in enumerate(batch):
            try:
                expected = expected_list[i]
                if expected is None:
                    errors += 1
                    continue

                response = responses[i]
                predicted = extract_answer(response)

                try:
                    is_correct = float(predicted) == float(expected) if predicted else False
                except:
                    is_correct = predicted == expected if predicted else False

                if is_correct:
                    correct += 1
                else:
                    incorrect += 1

                response_times.append(per_sample_time)
                sample_results.append({
                    'question': sample['question'],  # ✅ 전체 질문
                    'full_answer': sample['answer'],  # ✅ GSM8K 원본 정답 (풀이 과정 포함)
                    'expected_answer': expected,  # ✅ 추출된 정답 숫자
                    'predicted_answer': predicted,  # ✅ 모델이 예측한 숫자
                    'is_correct': is_correct,  # ✅ 정오표
                    'response': response,  # ✅ 모델의 전체 응답
                    'inference_time': f'{per_sample_time:.2f}s'
                })
            except Exception as e:
                errors += 1
                print(f"\n⚠️  Error on sample {start_idx + i}: {str(e)[:80]}")
    
    # Calculate metrics
    total = correct + incorrect
    accuracy = (correct / total * 100) if total > 0 else 0
    avg_time = np.mean(response_times) if response_times else 0
    
    # Cleanup
    del model, tokenizer
    torch.cuda.empty_cache()
    
    return {
        'model_name': model_name,
        'model_id': model_id,  # ✅ 실제 로드된 모델 ID 명시적 저장
        'correct': correct,
        'incorrect': incorrect,
        'errors': errors,
        'total_eval': total,
        'accuracy': accuracy,
        'avg_response_time': avg_time,
        'samples': sample_results
    }

# ==================== Main ====================

def main():
    """Run evaluation."""
    print(f"\n{'🚀 GSM8K Multi-Model Comparison':^70}")
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S'):^70}")
    print(f"{'='*70}")
    
    # Load dataset (allow choosing split and using all samples)
    print(f"\n📥 Loading GSM8K dataset (split={args.split})...")
    dataset = load_dataset('openai/gsm8k', 'main', split=args.split, cache_dir=args.cache_dir)
    print(f"✅ Dataset loaded ({args.split}): {len(dataset)} total samples")

    # Interpret num_samples: <=0 means use all samples
    if args.num_samples <= 0:
        num_to_use = len(dataset)
    else:
        num_to_use = min(args.num_samples, len(dataset))

    print(f"   Using: {num_to_use} samples for evaluation\n")
    
    # Evaluate all models
    all_results = {}
    for model_name, model_id in MODELS.items():
        try:
            result = evaluate_model(model_name, model_id, dataset, num_to_use)
            if result:
                all_results[model_name] = result
        except Exception as e:
            print(f"❌ Failed to evaluate {model_name}: {e}")
            continue
    
    # ==================== Display Results ====================
    
    print(f"\n\n{'='*70}")
    print(f"{'📈 RESULTS SUMMARY':^70}")
    print(f"{'='*70}\n")
    
    # Summary table
    print(f"{'Model':<25} {'Accuracy':<15} {'Correct/Total':<15} {'Avg Time':<15}")
    print(f"{'-'*70}")
    
    for name, result in all_results.items():
        acc_str = f"{result['accuracy']:.2f}%"
        correct_str = f"{result['correct']}/{result['total_eval']}"
        time_str = f"{result['avg_response_time']:.2f}s"
        print(f"{name:<25} {acc_str:<15} {correct_str:<15} {time_str:<15}")
    
    print(f"{'-'*70}\n")
    
    # Model ID 명시 (혼동 방지)
    print(f"{'='*70}")
    print(f"{'🔍 ACTUAL MODEL IDs':^70}")
    print(f"{'='*70}\n")
    for name, result in all_results.items():
        print(f"🔹 {name}")
        print(f"   └─ Model ID: {result['model_id']}\n")
    
    # Detailed results
    print(f"{'='*70}")
    print(f"{'📊 DETAILED BREAKDOWN':^70}")
    print(f"{'='*70}\n")
    
    for name, result in all_results.items():
        print(f"🔹 {name}")
        print(f"   ├─ Correct:        {result['correct']}/{result['total_eval']} ({result['accuracy']:.2f}%)")
        print(f"   ├─ Incorrect:      {result['incorrect']}")
        print(f"   ├─ Errors:         {result['errors']}")
        print(f"   └─ Avg Time/Sample: {result['avg_response_time']:.2f}s")
    
    # Ranking
    print(f"\n{'='*70}")
    print(f"{'🏆 RANKING':^70}")
    print(f"{'='*70}\n")
    
    ranked = sorted(all_results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    for rank, (name, result) in enumerate(ranked, 1):
        medal = ['🥇', '🥈', '🥉'][rank-1] if rank <= 3 else f"{rank}."
        print(f"{medal} {name:<25} {result['accuracy']:>6.2f}%")
    
    # Sample details
    print(f"\n{'='*70}")
    print(f"{'📋 SAMPLE PREDICTIONS (First 5)':^70}")
    print(f"{'='*70}\n")
    
    for name, result in all_results.items():
        print(f"\n{name}")
        print(f"Model ID: {result['model_id']}")
        print(f"{'-'*70}")
        for i, sample in enumerate(result['samples'][:5], 1):
            status = "✅" if sample['is_correct'] else "❌"
            print(f"\n{status} Sample {i}:")
            print(f"   Q: {sample['question'][:100]}{'...' if len(sample['question']) > 100 else ''}")
            print(f"   Expected: {sample['expected_answer']}")
            print(f"   Predicted: {sample['predicted_answer']}")
            print(f"   Time: {sample['inference_time']}")
        if len(result['samples']) > 5:
            print(f"\n   ... and {len(result['samples']) - 5} more samples")
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(args.output_dir, f'gsm8k_results_{timestamp}.json')
    
    # Prepare data for JSON
    json_results = {}
    for name, result in all_results.items():
        json_results[name] = {
            'model_name': result['model_name'],
            'model_id': result['model_id'],  # ✅ 실제 로드된 모델 ID
            'accuracy': result['accuracy'],
            'correct': result['correct'],
            'total_eval': result['total_eval'],
            'errors': result['errors'],
            'avg_response_time': float(result['avg_response_time']),
            'num_samples': num_to_use,
            'dataset_split': args.split,
            'evaluation_timestamp': timestamp,
            'detailed_results': [
                {
                    'sample_idx': i,
                    'question': sample['question'],
                    'full_gsm8k_answer': sample['full_answer'],
                    'expected_answer': sample['expected_answer'],
                    'predicted_answer': sample['predicted_answer'],
                    'is_correct': sample['is_correct'],
                    'model_response': sample['response'],
                    'inference_time': sample['inference_time']
                }
                for i, sample in enumerate(result['samples'])
            ]
        }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    
    print(f"\n\n{'='*70}")
    print(f"✅ Evaluation complete!")
    print(f"📁 Results saved to: {output_file}")
    print(f"   - Model ID: {output_file.replace('gsm8k_results_', 'model_').replace('.json', '')}")
    print(f"   - Samples: {len(list(all_results.values())[0]['samples']) if all_results else 0}")
    print(f"{'='*70}\n")

if __name__ == '__main__':
    main()
