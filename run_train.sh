export CUDA_LAUNCH_BLOCKING=1
export FLASH_ATTENTION_FORCE_DISABLE=1
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64

CUDA_VISIBLE_DEVICES=2 bash tools/dist.sh train projects/sasasa2va/configs/sasasa2va_qwen35_4b_scratch.py 1
# bash tools/dist.sh train projects/sa2va/configs/sa2va_qwenvl3/sa2va_qwen3_4b.py 4

# cd /mnt/bn/zilongdata-us/xiangtai/zt/godx
# python /mnt/bn/zilongdata-us/xiangtai/zt/godx/huge_model_train.py