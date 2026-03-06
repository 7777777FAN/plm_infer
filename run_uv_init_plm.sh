uv venv --python 3.11 .plm
source .plm/bin/activate

# export TORCH_CUDA_ARCH_LIST="9.0"
uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
uv pip install 'git+https://github.com/InternLM/xtuner.git'
uv pip install wheel
uv pip install -r requirements.txt

uv pip install pycocotools
uv pip install decord
uv pip install hydra-core
uv pip install bitsandbytes
uv pip install transformers==4.57