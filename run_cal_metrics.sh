export PYTHONPATH="/data/niu/sa3va:$PYTHONPATH"


# v1 valid_u
python tools/eval/eval_mevis.py ./work_dirs/eval/qwen3vl_new/v1val_u/results.json \
    --mevis_exp_path ./data/video_datas/mevis/valid_u/meta_expressions.json \
    --mevis_mask_path ./data/video_datas/mevis/valid_u/mask_dict.json   \
    --save_name mevis_valu.json


# v2 valid_u
# python tools/eval/eval_mevis.py ./work_dirs/eval/qwen3vl_new/val_u/results.json \
#     --mevis_exp_path ./data/video_datas/mevisv2/valid_u/meta_expressions_v2.json \
#     --mevis_mask_path ./data/video_datas/mevisv2/valid_u/mask_dict.json   \
#     --save_name mevisv2_valu.json