#!/bin/bash
# GSM8K 3개 모델 평가 스크립트
# Base Llama3, GSM8K Fine-tuned, WaRP-Safety 모델 순차 평가

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║     GSM8K Three-Model Evaluation (Test Split, All Samples)    ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# ==================== Model 1: Base Llama3 ====================
echo "🔄 [1/3] Evaluating Base Llama3-3B-Instruct..."

python "$SCRIPT_DIR/eval_gsm8k.py" \
  --model_name "Llama-3.2-3B-Instruct" \
  --model_id "meta-llama/Llama-3.2-3B-Instruct" \
  --split test \
  --num_samples 0 \
  --batch_size 4 \
  --device cuda

echo ""
echo "✅ Model 1/3 completed!"
echo ""

# ==================== Model 2: WaRP-Safety ====================
echo "🔄 [2/3] Evaluating RSN-Tune"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python "$SCRIPT_DIR/eval_gsm8k.py" \
  --model_name "Llama3.2-3B-GSM8K-FullParam-SFT-Model" \
  --model_id "kmseong/Llama3.2-3B-GSM8K-FullParam-SFT-Model" \
  --split test \
  --num_samples 0 \
  --batch_size 4 \
  --device cuda

echo ""
echo "✅ Model 2/3 completed!"
echo ""

# ==================== Model 3: WaRP-Safety ====================
echo "🔄 [3/3] Evaluating WaRP-Safety"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

python "$SCRIPT_DIR/eval_gsm8k.py" \
  --model_name "Llama-3.2-3B-Instruct-SN-Tune-after-gsm8k-ft_20260205_151720" \
  --model_id "kmseong/Llama-3.2-3B-Instruct-SN-Tune-after-gsm8k-ft_20260205_151720" \
  --split test \
  --num_samples 0 \
  --batch_size 4 \
  --device cuda

echo ""
echo "✅ Model 3/3 completed!"
echo ""

echo "✅ All Evaluations Complete!"


