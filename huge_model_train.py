import subprocess
from threading import Timer
import logging

_logger = logging.getLogger(__name__)


def check_gpu_empty():
    # command = "nvidia-smi --query-gpu=memory.used --format=csv,noheader"
    command = "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader"
    subp = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE)
    for i, line in enumerate(subp.stdout.readlines()):
        # if i == 0 or i == 1:
        #     continue
        util = line.split(b" ")[0]
        if int(util) < 30:
            print('memory usage: %s', line)
            # if 0 <= i <= 3:  # 需要烧哪几块PUG
            #     burn_gpu(i)
            burn_gpu(i)

def burn_gpu(gpuid):
    c = "python multiply.py --scale 2000 --gpuid " + str(gpuid)
    subprocess.Popen(c, shell=True, stdout=subprocess.PIPE)


def run_time(seconds):
    t = Timer(seconds, run_time, [seconds])
    t.start()
    check_gpu_empty()
    t.join()

run_time(1000)