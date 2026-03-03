export CUDA_LAUNCH_BLOCKING=1
export FLASH_ATTENTION_FORCE_DISABLE=1

bash tools/dist.sh train projects/sasasa2va/configs/sasasa2va_qwen35_4b_scratch.py 8
# bash tools/dist.sh train projects/sa2va/configs/sa2va_qwenvl3/sa2va_qwen3_4b.py 4

# cd /mnt/bn/zilongdata-us/xiangtai/zt/godx


# python /mnt/bn/zilongdata-us/xiangtai/zt/godx/huge_model_train.py