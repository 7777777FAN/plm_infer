
import torch

# 你的文件路径
pth = '/mnt/bn/zilongdata-us/xiangtai/zt/godx/model-PVUW-2026/qwen35-4b/iter_54200.pth'

# 1. 加载 state_dict
# 注意：如果是在 GPU 上训练的，可以使用 map_location='cpu' 避免显存压力
state_dict = torch.load(pth, map_location='cpu', weights_only=False)['state_dict']

# 如果是通过 PEFT 的 save_pretrained 保存的，
# 权重通常在 state_dict 根目录下，或者在某些特定的 key 下
# 打印总共包含多少个参数张量
print(f"Total keys in state_dict: {len(state_dict.keys())}\n")

print("--- 权重名称列表 ---")
for key in state_dict.keys():
    # 打印所有的 key
    print(key)

# 2. 专门检查你关心的模块是否被保存（针对 modules_to_save）
print("\n--- 检查 Embedding 和 LM_Head 相关权重 ---")
target_keywords = ['embed', 'lm_head', 'modules_to_save']
found_any = False

for key in state_dict.keys():
    if any(keyword in key.lower() for keyword in target_keywords):
        print(f"Found: {key} | Shape: {state_dict[key].shape}")
        found_any = True

if not found_any:
    print("未发现包含 'embed' 或 'lm_head' 的权重，说明词表可能未被保存。")