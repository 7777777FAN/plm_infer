
export PYTHONPATH=$PYTHONPATH:$(pwd)

python projects/sasasa2va/hf/convert_to_hf_plm.py \
    projects/sasasa2va/configs/sasasa2va_plm_8b_scratch.py \
    /mnt/bn/zilongdata-us/xiangtai/zt/godx/model-PVUW-2025/plm-8B/iter_34000.pth \
    --save-path work_dirs/hf/plm-8b

