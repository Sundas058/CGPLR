import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgplr.development import select_configuration

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['market1501', 'msmt17'], required=True)
    p.add_argument('--data-dir', default='data')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--config', default='configs/reference.json')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    root = Path(args.output_dir)
    candidates = {'A': [], 'B': ['--structural-weight', '.6', '--margin-weight', '.25', '--temporal-weight', '.15', '--temporal-window', '2', '--eps', '.50'], 'C': ['--structural-weight', '.4', '--margin-weight', '.35', '--temporal-weight', '.25', '--temporal-window', '4', '--eps', '.60']}
    results = []
    for seed in range(1, 6):
        fit = root / f'seed_{seed}' / 'source'
        shared = ['--config', args.config, '--dataset', args.dataset, '--data-dir', args.data_dir, '--seed', str(seed), '--split-seed', '42', '--device', args.device]
        subprocess.run([sys.executable, 'examples/train_cgplr.py', *shared, '--stage', 'source', '--imagenet', '--development-role', 'fit', '--output-dir', str(fit)], check=True)
        for candidate, flags in candidates.items():
            run = root / f'seed_{seed}' / candidate
            subprocess.run([sys.executable, 'examples/train_cgplr.py', *shared, '--stage', 'adapt', '--checkpoint', str(fit / 'source.pth'), '--development-role', 'adapt', '--output-dir', str(run), *flags], check=True)
            metrics = json.loads((run / 'metrics.json').read_text())
            timing = json.loads((run / 'timing.json').read_text())
            results.append(dict(candidate=candidate, seed=seed, mAP=metrics['mAP'], R1=metrics['R1'], seconds=timing['adaptation_wall_seconds']))
    selected = select_configuration(results)
    root.mkdir(parents=True, exist_ok=True)
    (root / 'selection.json').write_text(json.dumps(dict(dataset=args.dataset, selected=selected, flags=candidates[selected], results=results), indent=2))
if __name__ == '__main__':
    main()
