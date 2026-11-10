"""Isolate the added value of EMG-to-belt peak/onset/offset timing features."""
from pathlib import Path
from threadpoolctl import threadpool_limits
import run_breath_decoder as decoder

if __name__=='__main__':
    decoder.USE_LAG_FEATURES=True
    decoder.SENSORS=['Belt + EMG']
    decoder.HERE=Path(__file__).resolve().parent/'latency_ablation'
    (decoder.HERE/'models').mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):decoder.run()
