export PYTHONPATH="/data/niu/sa3va:$PYTHONPATH"

# CUDA_VISIBLE_DEVICES=1 python projects/sasasa2va/hf/convert_to_hf.py \
#     projects/sasasa2va/configs/sasasa2va_qwen3_8b_scratch.py \
#     /mnt/models/PVUW2026/qwen3vl-8b/iter_45288.pth  \
#     --save-path work_dirs/hf/qwen3vl/

CUDA_VISIBLE_DEVICES=0,1 projects/sasasa2va/evaluation/dist_test.sh \
    projects/sasasa2va/evaluation/ref_vos_eval.py \
    work_dirs/hf/qwen3vl 2 \
    --dataset MEVISv2_U \
    --work_dir work_dirs/eval/qwen3vl/val_u \
    --mode uniform_plus 