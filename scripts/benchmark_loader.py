"""Time data loading without training to select a workstation worker count."""
import sys
from pathlib import Path
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import get_dataloaders
from src.utils.config import load_config

if __name__ == '__main__':
    for workers in [0, 4]:
        cfg = load_config()
        cfg['data']['num_workers'] = workers
        started = time.perf_counter()
        loader = get_dataloaders(cfg)[0]
        for number, batch in enumerate(loader):
            if number == 99:
                break
        print(f'workers={workers}, 12800 samples: {time.perf_counter()-started:.2f}s', flush=True)
