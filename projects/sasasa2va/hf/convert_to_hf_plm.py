import argparse
import copy
import os.path as osp
import torch
from mmengine.dist import master_only
from xtuner.registry import BUILDER
from xtuner.configs import cfgs_name_path
from mmengine.config import Config
from mmengine.fileio import PetrelBackend, get_file_backend
from mmengine.config import ConfigDict
import os
import re

def convert_dict2config_dict(input):
    input = ConfigDict(**input)
    for key in input.keys():
        if isinstance(input[key], dict):
            input[key] = convert_dict2config_dict(input[key])
    return input

TORCH_DTYPE_MAP = dict(
    fp16=torch.float16, bf16=torch.bfloat16, fp32=torch.float32, auto='auto')

def parse_args():
    parser = argparse.ArgumentParser(description='toHF script')
    parser.add_argument('config', help='config file name or path.')
    parser.add_argument('pth_model', help='pth model file')
    parser.add_argument(
        '--save-path', type=str, default=None, help='save folder name')
    args = parser.parse_args()
    return args

@master_only
def master_print(msg):
    print(msg)

def main():
    args = parse_args()

    # build model
    if not osp.isfile(args.config):
        try:
            args.config = cfgs_name_path[args.config]
        except KeyError:
            raise FileNotFoundError(f'Cannot find {args.config}')

    # load config
    cfg = Config.fromfile(args.config)
    model = BUILDER.build(cfg.model)
    backend = get_file_backend(args.pth_model)

    if isinstance(backend, PetrelBackend):
        state_dict = torch.load(args.pth_model, map_location='cpu', weights_only=False)
    else:
        state_dict = torch.load(args.pth_model, map_location='cpu', weights_only=False)

    state_dict = state_dict['state_dict']

    model.load_state_dict(state_dict, strict=False)
    print(f'Load PTH model from {args.pth_model}')

    iter_str = os.path.basename(args.pth_model).split('.')[0]

    model._merge_lora()

    model.mllm.model.modules_to_save = None
    if hasattr(model.mllm.model.model, 'language_model'):
        # for internvl only; qwen has been fixed in mllm folder
        model.mllm.model.model.language_model.modules_to_save = None
    model.mllm.model.transfer_to_hf = True

    all_state_dict = model.all_state_dict()

    all_state_dict_new = {}

    # build the hf format model (sasasa2va: InternVL or Qwen3VL, all use SaSaSa2VA naming)
    arch_type = cfg.model.get('arch_type', 'internvl')
    print("arch_type:", arch_type)
    print(cfg.model)

    if 'qwen' in arch_type:
        from projects.sasasa2va.hf.models_qwen3vl.configuration_sasasa2va_chat import SaSaSa2VAChatConfigQwen
        from projects.sasasa2va.hf.models_qwen3vl.modeling_sasasa2va_qwen import SaSaSa2VAChatModelQwen
        config = SaSaSa2VAChatConfigQwen.from_pretrained(cfg.path)
    elif 'plm' in arch_type:
        from projects.sasasa2va.hf.models_plm.configuration_sasasa2va_chat import SaSaSa2VAChatConfigPLM
        from projects.sasasa2va.hf.models_plm.modeling_sasasa2va_plm import SaSaSa2VAChatModelPLM
        config = SaSaSa2VAChatConfigPLM.from_pretrained(cfg.path)
    else:
        from projects.sasasa2va.hf.models.configuration_sasasa2va_chat import SaSaSa2VAChatConfig
        from projects.sasasa2va.hf.models.modeling_sasasa2va_chat import SaSaSa2VAChatModel
        config = SaSaSa2VAChatConfig.from_pretrained(cfg.path)
    
    config_dict = config.to_dict()
    
    if 'qwen' in arch_type:
        config_dict["text_config"]["vocab_size"] = len(model.mllm.tokenizer)
        config_dict["tie_word_embeddings"] = False
    elif 'plm' in arch_type:
        config_dict["text_config"]["vocab_size"] = len(model.mllm.tokenizer)
        config_dict["tie_word_embeddings"] = False
    else:
        config_dict["llm_config"]["vocab_size"] = len(model.mllm.tokenizer)

    # Handle Jinja template modification for Qwen models
    template_str = cfg.template
    if 'qwen' in arch_type:
        print("Qwen model detected. Removing system prompt from Jinja template.")
        system_prompt_pattern = re.compile(
            r"{% if loop\.first and message\['role'] != 'system' %}.*?<\|im_end\|>\s*{% endif %}",
            re.DOTALL
        )
        template_str = system_prompt_pattern.sub('', template_str)

    config_dict["template"] = template_str


    if 'qwen' in arch_type:
        # for qwen
        name_map = {'mllm.': '', '.gamma': '.g_weight'}
        for key in all_state_dict.keys():
            new_key = copy.deepcopy(key)
            for _text in name_map.keys():
                new_key = new_key.replace(_text, name_map[_text])
            all_state_dict_new[new_key] = all_state_dict[key]

        config_dict['auto_map'] = \
        {'AutoConfig': 'configuration_sasasa2va_chat.SaSaSa2VAChatConfigQwen',
         'AutoModel': 'modeling_sasasa2va_qwen.SaSaSa2VAChatModelQwen',
         'AutoModelForCausalLM': 'modeling_sasasa2va_qwen.SaSaSa2VAChatModelQwen'}

        sa2va_hf_config = SaSaSa2VAChatConfigQwen(**config_dict)
        sa2va_hf_config.text_config.tie_word_embeddings = False

        sa2va_hf_config.save_pretrained("./tmp/sa2va_config_test_qwen")
    elif 'plm' in arch_type:
        # for plm
        name_map = {'mllm.': '', '.g_weight': '.gamma'}
        for key in all_state_dict.keys():
            new_key = copy.deepcopy(key)
            for _text in name_map.keys():
                if 'grounding_encoder' not in key:
                    new_key = new_key.replace(_text, name_map[_text])
                else:
                    if _text == '.g_weight':
                        new_key = new_key.replace(name_map[_text], _text)
            all_state_dict_new[new_key] = all_state_dict[key]

        config_dict['auto_map'] = \
        {'AutoConfig': 'configuration_sasasa2va_chat.SaSaSa2VAChatConfigPLM',
         'AutoModel': 'modeling_sasasa2va_plm.SaSaSa2VAChatModelPLM',
         'AutoModelForCausalLM': 'modeling_sasasa2va_plm.SaSaSa2VAChatModelPLM'}

        sa2va_hf_config = SaSaSa2VAChatConfigPLM(**config_dict)
        sa2va_hf_config.text_config.tie_word_embeddings = False

        sa2va_hf_config.save_pretrained("./tmp/sa2va_config_test_plm")
    else:
        name_map = {'mllm.model.': '', '.gamma': '.g_weight'}

        for key in all_state_dict.keys():
            new_key = copy.deepcopy(key)
            for _text in name_map.keys():
                new_key = new_key.replace(_text, name_map[_text])
            all_state_dict_new[new_key] = all_state_dict[key]
        
        config_dict['auto_map'] = \
        {'AutoConfig': 'configuration_sasasa2va_chat.SaSaSa2VAChatConfig',
         'AutoModel': 'modeling_sasasa2va_chat.SaSaSa2VAChatModel',
         'AutoModelForCausalLM': 'modeling_sasasa2va_chat.SaSaSa2VAChatModel'}
        
        sa2va_hf_config = SaSaSa2VAChatConfig(**config_dict)

    if 'qwen' in arch_type:
        # Qwen3VL: SaSaSa2VA
        hf_sa2va_model = SaSaSa2VAChatModelQwen(
            sa2va_hf_config, model=model.mllm.model
        )
    elif 'plm' in arch_type:
        hf_sa2va_model = SaSaSa2VAChatModelPLM(
            sa2va_hf_config, model=model.mllm.model
        )
    else:
        hf_sa2va_model = SaSaSa2VAChatModel(
            sa2va_hf_config, vision_model=model.mllm.model.vision_model,
            language_model=model.mllm.model.language_model,
        )

    missing_keys, unexpected_keys = hf_sa2va_model.load_state_dict(all_state_dict_new)

    if args.save_path is None:
        args.save_path = f"./{os.path.dirname(args.pth_model)}_{iter_str}_hf"
    
    sa2va_hf_config.save_pretrained("./tmp/sa2va_config_test")

    hf_sa2va_model.save_pretrained(args.save_path)

    if 'qwen' in arch_type:
        model.mllm.processor.save_pretrained(args.save_path)
    elif 'plm' in arch_type:
        model.mllm.processor.save_pretrained(args.save_path)
    else:
        model.mllm.tokenizer.save_pretrained(args.save_path)

    master_print("\n--- Weight Loading Report ---")
    if missing_keys:
        master_print(f"Warning: Missing keys: {missing_keys}")
    if unexpected_keys:
        master_print(f"Warning: Unexpected keys: {unexpected_keys}")
    if not missing_keys and not unexpected_keys:
        master_print("All keys matched successfully!")

    print(f"Save the hf model into {args.save_path}")

    # copy the files
    if 'qwen' in arch_type:
        if 'qwen3-vl' in cfg.path.lower():
            os.system(f"cp -pr ./projects/sasasa2va/hf/models_qwen3vl/* {args.save_path}")
        else:
            raise ValueError(f"Unsupported qwen model: {cfg.path}")
    elif 'plm' in arch_type:
        if 'Perception-LM' in cfg.path:
            os.system(f"cp -pr ./projects/sasasa2va/hf/models_plm/* {args.save_path}")
        else:
            raise ValueError(f"Unsupported plm model: {cfg.path}")
    else:
        os.system(f"cp -pr ./projects/sasasa2va/hf/models/* {args.save_path}")

if __name__ == '__main__':
    main()