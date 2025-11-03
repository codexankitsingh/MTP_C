#!/usr/bin/env python3
"""
plot_convergence.py

Generate GA convergence plots (best J vs generations) for different numbers of EVs
using the priority scheduling pipeline (pipeline.py). Chargers (M) fixed to 30.
"""

import json
import os
import subprocess
import sys
from typing import List

import matplotlib.pyplot as plt


def run_pipeline_with_history(ev_file: str, chargers: int, max_vehicles: int, history_out: str) -> List[float]:
    cmd = [
        sys.executable,
        os.path.abspath('pipeline.py'),
        '--ev-file', ev_file,
        '--chargers', str(chargers),
        '--emit-history',
        '--history-file', history_out,
        '--max-vehicles', str(max_vehicles)
    ]
    print('Running:', ' '.join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print('Error running pipeline:', res.stdout, res.stderr)
        return []
    try:
        with open(history_out, 'r') as fh:
            data = json.load(fh)
        return data.get('history_best_J', [])
    except Exception as e:
        print('Failed to read history file:', e)
        return []


def main():
    base_dir = os.path.abspath(os.path.dirname(__file__))
    ev_file = os.path.join(base_dir, 'evs.csv')
    out_dir = os.path.join(base_dir, 'comparison_results')
    os.makedirs(out_dir, exist_ok=True)

    chargers = 30
    fleet_sizes = [100, 200, 300, 400, 500]

    curves = {}
    for n in fleet_sizes:
        hist_path = os.path.join(out_dir, f'ga_history_N{n}.json')
        history = run_pipeline_with_history(ev_file, chargers, n, hist_path)
        if history:
            curves[n] = history

    if not curves:
        print('No convergence histories generated. Exiting.')
        return

    # Align x-axis across curves by trimming/padding to min common length
    min_len = min(len(h) for h in curves.values())
    plt.figure(figsize=(12, 7))
    for n, hist in sorted(curves.items()):
        y = hist[:min_len]
        x = list(range(len(y)))
        plt.plot(x, y, label=f'N={n}', linewidth=2)

    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Best Objective J', fontsize=12)
    plt.title('GA Convergence: Best J vs Generations (M=30 chargers)', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3, linestyle='--')
    plt.legend()
    out_path = os.path.join(out_dir, 'convergence_priority_M30.png')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print('Saved convergence plot to:', out_path)


if __name__ == '__main__':
    main()


