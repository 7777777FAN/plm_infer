import argparse
import json
import os

import mmengine
import numpy as np
from PIL import Image

import torch
import torch.distributed
import torch.utils.data
import tqdm
from transformers import AutoModel, AutoTokenizer, AutoConfig, AutoProcessor

from projects.sasasa2va.evaluation.dataset import RefVOSDataset
from projects.sasasa2va.evaluation.utils import _init_dist_pytorch, _init_dist_slurm, get_dist_info, get_rank, collect_results_cpu

import concurrent.futures
from pycocotools import mask as cocomask


def async_func(executor, func, **kwargs):
    future = executor.submit(func, **kwargs)
    return future


def mask_to_rle(mask):
    rle = []
    for m in mask:
        rle.append(cocomask.encode(np.asfortranarray(m.astype(np.uint8))))
        rle[-1]['counts'] = rle[-1]['counts'].decode()
    return rle


def mask_save(item, mask_prediction, work_dir, selected_frame_indexes=None):
    """Save predicted masks. For RefVOS Qwen3VL, masks are for 100 selected frames; use selected_frame_indexes to map to frame names."""
    vid_id = item['video_id']
    exp_id = item['exp_id']
    save_path = os.path.join(work_dir, 'Annotations', vid_id, exp_id)
    mmengine.mkdir_or_exist(save_path)
    frame_names = item['frames']
    for id_m, mask in enumerate(mask_prediction):
        if selected_frame_indexes is not None and id_m < len(selected_frame_indexes):
            frame_idx = selected_frame_indexes[id_m]
            file_name = frame_names[frame_idx] if frame_idx < len(frame_names) else f"frame_{id_m}"
        else:
            file_name = frame_names[id_m] if id_m < len(frame_names) else f"frame_{id_m}"
        mask = Image.fromarray(mask.astype(np.float32) * 255).convert('L')
        save_file = os.path.join(save_path, file_name + ".png")
        mask.save(save_file)


DATASETS_INFO = {
    'MEVIS': {
        'data_root': 'data/video_datas/mevis/valid/',
        'image_folder': 'data/video_datas/mevis/valid/JPEGImages',
        'expression_file': 'data/video_datas/mevis/valid/meta_expressions.json',
        'mask_file': None,
        'selected_frame_file': 'data/mevis_q_frame/valid/selected_frames.json'
    },
    'MEVIS_U': {
        'data_root': 'data/video_datas/mevis/valid_u/',
        'image_folder': 'data/video_datas/mevis/valid_u/JPEGImages',
        'expression_file': 'data/video_datas/mevis/valid_u/meta_expressions.json',
        'mask_file': 'data/video_datas/mevis/valid_u/mask_dict.json',
        'selected_frame_file': 'data/mevis_q_frame/valid_u/selected_frames.json'
    },
    # 'MEVISv2': {
    #     'data_root': 'data/video_datas/mevisv2/valid/',
    #     'image_folder': 'data/video_datas/mevisv2/valid/JPEGImages',
    #     'expression_file': 'data/video_datas/mevisv2/valid/meta_expressions_v2_release.json',
    #     'mask_file': None,
    #     'selected_frame_file': None
    # },
    # 'MEVISv2_U': {
    #     'data_root': 'data/video_datas/mevisv2/valid_u/',
    #     'image_folder': 'data/video_datas/mevisv2/valid_u/JPEGImages',
    #     'expression_file': 'data/video_datas/mevisv2/valid_u/meta_expressions_v2.json',
    #     'mask_file': 'data/video_datas/mevisv2/valid_u/mask_dict.json',
    #     'selected_frame_file': None
    # },
    'MEVISv2': {
        'data_root': '/data/datasets/cv/ref_vos/mevis_v2/valid/',
        'image_folder': '/data/datasets/cv/ref_vos/mevis_v2/valid/JPEGImages',
        'expression_file': '/data/datasets/cv/ref_vos/mevis_v2/valid/meta_expressions_v2_release.json',
        'mask_file': None,
        'selected_frame_file': None
    },
    'MEVISv2_U': {
        'data_root': '/data/datasets/cv/ref_vos/mevis_v2/valid_u/',
        'image_folder': '/data/datasets/cv/ref_vos/mevis_v2/valid_u/JPEGImages',
        'expression_file': '/data/datasets/cv/ref_vos/mevis_v2/valid_u/meta_expressions_v2.json',
        'mask_file': '/data/datasets/cv/ref_vos/mevis_v2/valid_u/mask_dict.json',
        'selected_frame_file': None
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description='RefVOS')
    parser.add_argument('model_path', help='hf model path.')
    parser.add_argument(
        '--dataset',
        choices=DATASETS_INFO.keys(),
        default='MEVIS',
        help='Specify a dataset')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    parser.add_argument('--submit', action='store_true')
    parser.add_argument('--mode', type=str, default='default')
    parser.add_argument('--print_answer', action='store_true', default=False)
    parser.add_argument('--work_dir', type=str, default=None)
    parser.add_argument('--deepspeed', type=str, default=None) # dummy
    parser.add_argument('--samurai', action='store_true', default=False)
    
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


if __name__ == '__main__':
    args = parse_args()

    work_dir = args.work_dir
    if work_dir is None:
        work_dir = 'work_dirs/foobar'

    if args.launcher == 'none':
        rank = 0
        world_size = 1
    elif args.launcher == 'pytorch':
        _init_dist_pytorch('nccl')
        rank, world_size = get_dist_info()
    elif args.launcher == 'slurm':
        _init_dist_slurm('nccl')
        rank, world_size = get_dist_info()

    # Detect Qwen3VL (SaSaSa2VA): need processor for predict_forward
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    is_qwen3vl = getattr(config, 'model_type', '') == 'sasasa2va_chat' and hasattr(config, 'text_config')
    if is_qwen3vl:
        processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        tokenizer = processor.tokenizer
    else:
        processor = None
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        trust_remote_code=True,
    ).eval().cuda()

    dataset_info = DATASETS_INFO[args.dataset]


    dataset = RefVOSDataset(
        image_folder=dataset_info['image_folder'],
        expression_file=dataset_info['expression_file'],
        mask_file=dataset_info['mask_file'],
        selected_frame_file=dataset_info.get('selected_frame_file', None)
    )

    sampler = torch.utils.data.DistributedSampler(
        dataset, 
        num_replicas=world_size, 
        rank=rank, 
        shuffle=False,
        drop_last=False
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        sampler=sampler,
        batch_size=1,
        num_workers=2,
        pin_memory=False,
        collate_fn=lambda x:x[0],
    )
    results = []
    executor = concurrent.futures.ThreadPoolExecutor()
    for item in tqdm.tqdm(dataloader):
        with torch.no_grad():
            predict_kw = dict(
                video=item['images'],
                text=item['text_prompt'],
                mode=args.mode,
                print_answer=args.print_answer,
                selected_fids=item.get('selected_fids', None),
            )
            if is_qwen3vl:
                predict_kw['processor'] = processor
            else:
                predict_kw['tokenizer'] = tokenizer
            result = model.predict_forward(**predict_kw)

        text_idx = 0
        text_prediction = result['prediction']
        if len(result['prediction_masks']) > 0:
            mask_prediction = result['prediction_masks'][text_idx]
        else:
            print(text_prediction)
            mask_prediction = np.zeros((item['length'], item['ori_height'], item['ori_width']), dtype=np.uint8)

        selected_frame_indexes = result.get('selected_frame_indexes', None)
        if args.submit:
            async_func(executor, mask_save, item=item, mask_prediction=mask_prediction, work_dir=work_dir, selected_frame_indexes=selected_frame_indexes)
            encoded_mask = None
        else:
            encoded_mask = mask_to_rle(mask_prediction)

        result = {
            'index': item['index'],
            'video_id': item['video_id'],
            'exp_id': item['exp_id'],
            'text_prediction': text_prediction,
            'frames': item['frames'],
            'exp': item['text_prompt'],
            'prediction_masks': encoded_mask,

        }
        results.append(result)


    executor.shutdown(wait=True)
    print(f'[Rank {rank}] : Finished.')
    
    if not args.submit:
        results = collect_results_cpu(results, len(dataset))
        if get_rank() == 0:
            final_results = {}
            for item in results:
                vid_id = item['video_id']
                exp_id = item['exp_id']
                if vid_id not in final_results:
                    final_results[vid_id] = {}
                assert exp_id not in final_results[vid_id]
                final_results[vid_id][exp_id] = item
            os.makedirs(work_dir, exist_ok=True)
            json.dump(final_results, open(f'{work_dir}/results.json', 'w'))

    if rank == 0:
        print('Done')

