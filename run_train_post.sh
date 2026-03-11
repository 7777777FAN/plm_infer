LOG_DIR="./log_post"
mkdir -p ${LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/${TIMESTAMP}.log"

echo "Training started. Clean log will be saved to: ${LOG_FILE}"

# CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist.sh train projects/sasasa2va/configs/sasasa2va_plm_8b_scratch.py 4 \
#     2>&1 | tee >(sed 's/\x1B\[[0-9;]*[mK]//g' > ${LOG_FILE})


bash tools/dist.sh train projects/sasasa2va/configs/sasasa2va_in25_26b_post_train.py 8 \
    2>&1 | tee >(sed 's/\x1B\[[0-9;]*[mK]//g' > ${LOG_FILE})


# ======================== DEBUG ========================
# bash tools/dist.sh train projects/sasasa2va/configs/sasasa2va_plm_8b_scratch.py 1 \
#     2>&1 | tee >(sed 's/\x1B\[[0-9;]*[mK]//g' > ${LOG_FILE})

# bash tools/dist.sh train projects/sa2va/configs/sa2va_qwenvl3/sa2va_qwen3_4b.py 4

cd /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va
python /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va/huge_model_train.py