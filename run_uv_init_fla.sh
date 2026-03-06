uv venv --python 3.11 .sa3va_fla
source .sa3va_fla/bin/activate

# export TORCH_CUDA_ARCH_LIST="9.0"

uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
uv pip install triton==3.3.1

uv pip install 'git+https://github.com/InternLM/xtuner.git'

uv pip install deepspeed
uv pip install decord
uv pip install hydra-core
uv pip install pycocotools
uv pip install bitsandbytes==0.48

uv pip install transformers==5.2.0
uv pip install wheel packaging
uv pip install causal_conv1d==1.6.0 --no-build-isolation
uv pip install git+https://github.com/fla-org/flash-linear-attention

# 网友编译的适用于torch2.10的flash attn
# uv pip install "https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.10-cp312/flash_attn-2.8.3%2Bcu12torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# 2.8.3
# uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
# uv pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl

