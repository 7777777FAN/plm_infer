export PYTHONPATH="/data/niu/sa3va:$PYTHONPATH"


LOG_DIR="./log_PLM_inference"
mkdir -p ${LOG_DIR}
TIMESTAMP=$(date +%Y%m%d_%H%M2%S)
LOG_FILE="${LOG_DIR}/${TIMESTAMP}.log"


projects/sasasa2va/evaluation/dist_test.sh \
    projects/sasasa2va/evaluation/ref_vos_eval.py \
    work_dirs/hf/plm-8b 8 \
    --dataset MEVISv2 \
    --work_dir work_dirs/eval/plm-8b/val \
    --mode uniform_plus \
    --submit \
    2>&1 | tee >(sed 's/\x1B\[[0-9;]*[mK]//g' > ${LOG_FILE})

# cd /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va
# python /mnt/bn/zilongdata-us/xiangtai/zt/godx/niu/sa3va/huge_model_train.py