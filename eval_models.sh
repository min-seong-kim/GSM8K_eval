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
echo "🔄 [1/3] Llama3.2-3B-GSM8K-..."

python "$SCRIPT_DIR/eval_gsm8k.py" \
  --model_name "Llama-3.2-3B-only-RSN-Tune-high-ratio_20260303_094402" \
  --model_id "kmseong/Llama-3.2-3B-only-RSN-Tune-high-ratio_20260303_094402" \
  --split test \
  --num_samples 0 \
  --batch_size 4 \
  --device cuda

echo ""
echo "✅ Model 1/3 completed!"
echo ""

# # ==================== Model 2: WaRP-Safety ====================
# echo "🔄 [2/3] Evaluating RSN-Tune"
# echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# python "$SCRIPT_DIR/eval_gsm8k.py" \
#   --model_name "Llama-3.2-3B-GSM8k-ft-after-RSN-Tuned_20260226_004016" \
#   --model_id "kmseong/Llama-3.2-3B-GSM8k-ft-after-RSN-Tuned_20260226_004016" \
#   --split test \
#   --num_samples 0 \
#   --batch_size 4 \
#   --device cuda

# echo ""
# echo "✅ Model 2/3 completed!"
# echo ""

# # ==================== Model 3: WaRP-Safety ====================
# echo "🔄 [3/3] Evaluating WaRP-Safety"
# echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# python "$SCRIPT_DIR/eval_gsm8k.py" \
#   --model_name "safety-warp-Llama-3.2-3b-phase3-base-start" \
#   --model_id "kmseong/safety-warp-Llama-3.2-3b-phase3-base-start" \
#   --split test \
#   --num_samples 0 \
#   --batch_size 4 \
#   --device cuda

# echo ""
# echo "✅ Model 3/3 completed!"
# echo ""

# echo "✅ All Evaluations Complete!"
