export PYTHONPATH="/data/niu/sa3va:$PYTHONPATH"

# python projects/sasasa2va/hf/convert_to_hf.py \
#     projects/sasasa2va/configs/sasasa2va_qwen3_8b_scratch.py \
#     /mnt/bn/zilongdata-us/xiangtai/zt/godx/model-PVUW-2025/qwen3vl-8b/iter_45288.pth  \
#     --save-path work_dirs/hf/qwen3vl/

# projects/sasasa2va/evaluation/dist_test.sh \
#     projects/sasasa2va/evaluation/ref_vos_eval.py \
#     work_dirs/hf/qwen3vl 8 \
#     --dataset MEVISv2_U \
#     --work_dir work_dirs/eval/qwen3vl_new/val_u \
#     --mode uniform_plus 

projects/sasasa2va/evaluation/dist_test.sh \
    projects/sasasa2va/evaluation/ref_vos_eval.py \
    work_dirs/hf/SaSaSa2VA-26B 8 \
    --dataset MEVISv2_U \
    --work_dir work_dirs/eval/SaSaSa2VA-26B/val_u \
    --mode uniform_plus 

# projects/sasasa2va/evaluation/dist_test.sh \
#     projects/sasasa2va/evaluation/ref_vos_eval.py \
#     work_dirs/hf/qwen3vl 8 \
#     --dataset MEVISv2 \
#     --work_dir work_dirs/eval/qwen3vl/val \
#     --mode uniform_plus \
#     --submit

# projects/sasasa2va/evaluation/dist_test.sh \
#     projects/sasasa2va/evaluation/ref_vos_eval.py \
#     work_dirs/hf/qwen3vl 8 \
#     --dataset MEVIS_U \
#     --work_dir work_dirs/eval/qwen3vl_new/v1val_u \
#     --mode uniform_plus 

# projects/sasasa2va/evaluation/dist_test.sh \
#     projects/sasasa2va/evaluation/ref_vos_eval.py \
#     work_dirs/hf/qwen3vl 8 \
#     --dataset MEVIS \
#     --work_dir work_dirs/eval/qwen3vl/v1val \
#     --mode uniform_plus \
#     --submit

cd /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va
python /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va/huge_model_train.py