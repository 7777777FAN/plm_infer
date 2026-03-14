import torch
from torch import nn
from transformers import (AutoModel, GenerationConfig, PerceptionLMForConditionalGeneration)
from transformers.modeling_utils import PreTrainedModel

try:
    from .configuration_sasasa2va_chat import SaSaSa2VAChatConfigPLM
    from .sam2 import SAM2
except ImportError:
    from configuration_sasasa2va_chat import SaSaSa2VAChatConfigPLM
    from sam2 import SAM2

import numpy as np
from torchvision.transforms.functional import to_pil_image

import torch.nn.functional as F

from PIL import Image


class DirectResize:
    def __init__(self, target_length: int) -> None:
        self.target_length = target_length

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        """
        Expects a numpy array with shape HxWxC in uint8 format.
        """
        img = to_pil_image(image, mode='RGB')
        return np.array(img.resize((self.target_length, self.target_length)))

class SaSaSa2VAChatModelPLM(PreTrainedModel):
    config_class = SaSaSa2VAChatConfigPLM
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _no_split_modules = ['SAM2']
    _supports_flash_attn_2 = False
    _supports_flash_attn = True
    supports_gradient_checkpointing = True

    def __init__(self, config: SaSaSa2VAChatConfigPLM, model=None, use_flash_attn=True):
        super().__init__(config)
        self.extra_image_processor = DirectResize(target_length=1024, )

        self.min_pixels = 256 * 28 * 28
        self.max_pixels = 2048 * 28 * 28

        self.torch_dtype = torch.bfloat16

        if model is not None:
            self.model=model
        else:
            self.model = PerceptionLMForConditionalGeneration(config)

        llm_hidden_size = config.text_config.hidden_size

        self.grounding_encoder = SAM2()
        out_dim = self.grounding_encoder.hidden_dim
        in_dim = llm_hidden_size
        self.text_hidden_fcs = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim), nn.Dropout(0.0)
        )

    @property
    def lm_head(self):
        return self.model.lm_head

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.model.get_output_embeddings()

    def predict_forward(
            self,
            image=None,
            video=None,
            text=None,
            past_text='',
            mask_prompts=None,
            tokenizer=None,
            processor=None,
            mode='uniform',
            print_answer=False,
            samurai=False,
            selected_fids=None,
    ):
        # Qwen3VL requires processor (includes tokenizer and image processor)
        if processor is not None:
            self.processor = processor
        elif tokenizer is not None and hasattr(self, 'processor') and self.processor is not None:
            pass
        else:
            raise ValueError("SaSaSa2VAChatModelPLM.predict_forward requires processor= (e.g. Qwen3VLProcessor.from_pretrained).")
        
        self.seg_token_idx = self.processor.tokenizer.convert_tokens_to_ids('[SEG]')

        text = text.replace('<image>', "")

        if image is None and video is None and '<image>' not in past_text:
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": past_text + text},
                    ],
                }
            ]

            # Preparation for inference
            processsed_text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )

            
            mm_inputs = self.processor(
                text=[processsed_text],
                images=None,
                videos=None,
                padding=True,
                return_tensors="pt",
            )
            mm_inputs = mm_inputs.to(self.device)

            ret_masks = []
        else:
            input_dict = {}
            if video is not None:
                pixel_values = []
                compressed_images = []
                extra_pixel_values = []
                ori_image_size = video[0].size
                for frame_image in video:
                    assert ori_image_size == frame_image.size
                    g_image = np.array(frame_image)  # for grounding
                    g_image = self.extra_image_processor.apply_image(g_image)
                    g_image = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                    extra_pixel_values.append(g_image)

                assert mode in ['uniform', 'uniform_plus', 'q_frame', 'wrap_around', 'wrap_around_plus'] 
                if mode in ['wrap_around', 'wrap_around_plus']:
                    if len(video) <= 100 or mode == 'wrap_around':
                        selected_frame_indexes = np.arange(100) % len(video)
                        selected_frame_indexes.sort()
                    else:
                        selected_frame_indexes = [int(i * len(video) / 100) for i in range(100)]
                elif 'uniform_plus' == mode:
                    selected_frame_indexes = [int(i * len(video) / 100) for i in range(100)]
                elif 'q_frame' == mode:
                    if selected_fids:
                        assert len(selected_fids) == 100
                        selected_frame_indexes = selected_fids  # pre-sorted
                    else:
                        raise RuntimeError('q_frame mode needs pre-selected frame indexs.')
                else:   # default: uniform
                    selected_frame_indexes = [int(i * len(video) / 100) for i in range(100)]

                for idx in range(0, len(selected_frame_indexes), 10):
                    batch_index = selected_frame_indexes[idx:idx+10]
                    batch = [video[j] for j in batch_index]
                    assert len(batch) == 10

                    first_img = batch[0].resize((448, 448))
                    pixel_values.append(first_img)

                    width, height = ori_image_size
                    
                    grid = Image.new('RGB', (width * 3, height * 3))
                    for idx, image in enumerate(batch[1:10]):
                        row = idx // 3
                        col = idx % 3
                        grid.paste(image, (col * width, row * height))

                    aggregate_img = grid.resize((448, 448))
                    pixel_values.append(aggregate_img)

                g_pixel_values = torch.stack([
                    self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values
                ]).to(self.torch_dtype)
                # content: 100 selected frames, ref 448x448 / non-ref 160x160 (align with training)
                content = []
                for frame_idx, frame_image in enumerate(pixel_values):
                    frame_image = frame_image.convert('RGB')
                    content.append({"type": "image", "image": frame_image})
                content.append({"type": "text", "text": text})
                messages = [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]

                mm_inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=True,
                    images_kwargs={
                        'vision_input_type': None,
                        'tile_size': 448    # 448
                    }
                )
                mm_inputs = mm_inputs.to(self.device)

                num_frames = 100
                input_dict['selected_frame_indexes'] = selected_frame_indexes
                input_dict['mode'] = mode

            else:
                ori_image_size = image.size
                
                # prepare grounding images
                g_image = np.array(image)  # for grounding
                g_image = self.extra_image_processor.apply_image(g_image)
                g_pixel_values = torch.from_numpy(g_image).permute(2, 0, 1).contiguous().to(self.torch_dtype)
                extra_pixel_values = [g_pixel_values]
                g_pixel_values = torch.stack([
                    self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values
                ]).to(self.torch_dtype)

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": image,
                            },
                            {"type": "text", "text": text},
                        ],
                    }
                ]
                # Preparation for inference
                mm_inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_tensors="pt",
                    return_dict=True,
                    images_kwargs={
                        'vision_input_type': None,
                        'tile_size': self.image_size    # 448
                    }
                )
                mm_inputs = mm_inputs.to(self.device)

                num_frames = 1
            
            input_dict['g_pixel_values'] = g_pixel_values
            ret_masks = []

        generate_output = self.model.generate(
            **mm_inputs,
            max_new_tokens=2048,
            do_sample=False,
            output_hidden_states=True,
            return_dict_in_generate=True
        )

        generate_output_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(mm_inputs.input_ids, generate_output.sequences)
        ]

        predict = self.processor.batch_decode(generate_output_trimmed, skip_special_tokens=False)[0].strip()

        if image is None and video is None and '<image>' not in past_text:
            return {'prediction': predict, 'prediction_masks': ret_masks, }

        # if have seg result, find the seg hidden states
        hidden_states = generate_output.hidden_states
        last_hidden_states = [item[-1][0] for item in hidden_states]
        last_hidden_states = torch.cat(last_hidden_states, dim=0)
        seg_hidden_states = get_seg_hidden_states(
            last_hidden_states, generate_output.sequences[0][:-1],
            seg_id=self.seg_token_idx
        )
        all_seg_hidden_states = self.text_hidden_fcs(seg_hidden_states)
        # Align with InternVL: 10 [SEG] per 10 clips, pad/trim to 10; then frame2clip mapping
        n_seg = all_seg_hidden_states.shape[0]

        if n_seg != 0:
            if n_seg != 10:
                if n_seg > 10:
                    all_seg_hidden_states = all_seg_hidden_states[:10]
                else:
                    last = all_seg_hidden_states[-1:].repeat(10 - n_seg, 1)
                    all_seg_hidden_states = torch.cat([all_seg_hidden_states, last], dim=0)
            n_seg = all_seg_hidden_states.shape[0]

            g_pixel_values = input_dict['g_pixel_values']
            g_pixel_values_len = len(g_pixel_values)
            selected_frame_indexes = input_dict.get('selected_frame_indexes')
            mode = input_dict.get('mode', 'uniform')
            if selected_frame_indexes is None:
                selected_frame_indexes = list(range(g_pixel_values_len))
            frame2clip, propagate = reverse_index(g_pixel_values_len, mode, selected_frame_indexes=selected_frame_indexes)
            unsequeezed_seg_hidden_states = []
            for idx in range(len(frame2clip)):
                clip_idx = frame2clip[idx] if frame2clip[idx] < n_seg else n_seg - 1
                unsequeezed_seg_hidden_states.append(all_seg_hidden_states[clip_idx].unsqueeze(0))

            if mode in ['uniform_plus', 'q_frame'] and g_pixel_values_len < len(frame2clip):
                ori_frame_len = g_pixel_values_len
                g_pixel_values = [g_pixel_values[i] for i in selected_frame_indexes]
            sam_states = self.grounding_encoder.get_sam2_embeddings(g_pixel_values)
            if propagate:
                pred_masks = self.grounding_encoder.language_embd_inference(sam_states, unsequeezed_seg_hidden_states)
            else:
                pred_masks = self.grounding_encoder.language_embd_inference_sasasa2va(sam_states, unsequeezed_seg_hidden_states)
            if mode in ['uniform_plus', 'q_frame'] and g_pixel_values_len < len(frame2clip):
                pred_masks_new = []
                for fid in range(ori_frame_len):
                    avg_mask = torch.tensor(selected_frame_indexes, device=pred_masks.device) == fid
                    pred_masks_new.append(pred_masks[avg_mask].mean(dim=0, keepdim=True))
                pred_masks = torch.cat(pred_masks_new, dim=0)
            w, h = ori_image_size
            masks = F.interpolate(pred_masks, size=(h, w), mode='bilinear', align_corners=False)
            masks = masks[:, 0]
            masks = masks.sigmoid() > 0.5
            masks = masks.cpu().numpy()
            ret_masks.append(masks)
        else:
            print(f"0个Seg token, skip：{text}:{predict}")

        out = {'prediction': predict, 'prediction_masks': ret_masks}
        # if 'selected_frame_indexes' in input_dict:
        #     out['selected_frame_indexes'] = input_dict['selected_frame_indexes']
        return out

def reverse_index(len_frames, mode, selected_frame_indexes):
    """
    returns: frame2clip idx, whether to propagate (same as InternVL)
    """
    if len_frames == 100:
        return [i for i in range(10) for _ in range(10)], False
    if mode in ['wrap_around_plus', 'wrap_around']:
        if len_frames < 100:
            selected_frame_indexes = np.arange(100) % len_frames
            selected_frame_indexes.sort()
            frame2clip = []
            for frame_index in range(len_frames):
                positions = np.where(selected_frame_indexes == frame_index)[0]
                first_clip_id = sorted(set(positions // 10))[0]
                frame2clip.append(first_clip_id)
            return frame2clip, False
        else:
            if mode == 'wrap_around_plus':
                return [frame_index * 10 // len_frames for frame_index in range(len_frames)], False
            else:
                return [i for i in range(10) for _ in range(10)], True
    elif mode == 'uniform_plus':
        if len_frames < 100:
            return [i for i in range(10) for _ in range(10)], False
        else:
            return [frame_index * 10 // len_frames for frame_index in range(len_frames)], False
    elif mode == 'q_frame':
        if len_frames < 100:
            return [i for i in range(10) for _ in range(10)], False
        else:
            return [i for i in range(10) for _ in range(10)], True
    else:
        return [frame_index * 10 // len_frames for frame_index in range(len_frames)], False


def get_seg_hidden_states(hidden_states, output_ids, seg_id):
    seg_mask = output_ids == seg_id
    n_out = len(seg_mask)
    if n_out == 0:
        return hidden_states[0:0]
    return hidden_states[-n_out:][seg_mask]
