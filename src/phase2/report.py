"""Generate reproducible reports and publication-ready static comparison plots."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS={'FIFO':'#7a8697','LRU':'#2674c6','LFU':'#bd6f22','OPT':'#1b856f','GRU-AI':'#793baf'}


def read(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def produce(root):
    root=Path(root);out=root/'results/phase2';plots=out/'plots';plots.mkdir(exist_ok=True)
    rows=read(out/'ai_comparison.csv');summary=read(out/'ai_improvement_latency.csv')
    epochs=read(out/'training_metrics.csv');metrics=read(out/'prediction_metrics.csv')
    config=json.loads((out/'model_config.json').read_text())
    frames=[4,8,16,32,64]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        fig.savefig(plots/f'{name}.png',dpi=180,bbox_inches='tight')
        fig.savefig(plots/f'{name}.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for i,trace in enumerate(('GCC','SWIM')):
        for algorithm,color in COLORS.items():
            values=[next(r for r in rows if r['trace']==trace and int(r['frames'])==f and r['algorithm']==algorithm) for f in frames]
            axes[i,0].plot(frames,[int(r['page_faults']) for r in values],marker='o',label=algorithm,color=color)
            axes[i,1].plot(frames,[float(r['hit_rate'])*100 for r in values],marker='o',label=algorithm,color=color)
        for j,title in enumerate(('Page faults (lower is better)','Hit rate (higher is better)')):
            ax=axes[i,j];ax.set_title(f'{trace} · {title}');ax.set_xlabel('Frames');ax.set_xticks(frames);ax.grid(alpha=.2)
        axes[i,0].set_ylabel('Page faults');axes[i,1].set_ylabel('Hit rate (%)')
    axes[0,0].legend(ncol=3,fontsize=9)
    fig.suptitle('Held-out test comparison · 150,000 requests per trace · cold caches',fontsize=14)
    save(fig,'algorithm_comparison')
    fig,axes=plt.subplots(1,3,figsize=(14,4.2),constrained_layout=True)
    for ax,key,title in zip(axes,('loss','mae','rmse'),('Censored loss in log-distance space','MAE · uncensored query targets','RMSE · uncensored query targets')):
        for part,color in (('training','#2674c6'),('validation','#bd6f22')):
            ax.plot([int(r['epoch']) for r in epochs],[float(r[f'{part}_{key}']) for r in epochs],marker='o',color=color,label=part)
        ax.axvline(config['selected_epoch'],linestyle='--',color='#793baf',label='Selected checkpoint')
        ax.set_title(title,fontsize=11);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
        if key!='loss':ax.set_ylabel('Reference steps')
    axes[0].legend(fontsize=9);save(fig,'training_metrics')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for ax,trace in zip(axes,('GCC','SWIM')):
        values=[r for r in summary if r['trace']==trace]
        for policy in ('FIFO','LRU','LFU'):
            ax.plot(frames,[float(r[f'improvement_vs_{policy.lower()}_percent']) for r in values],marker='o',color=COLORS[policy],label=f'vs {policy}')
        ax.axhline(0,color='#444',linewidth=1);ax.set_title(trace);ax.set_xlabel('Frames');ax.set_xticks(frames)
        ax.set_ylabel('GRU-AI fault reduction (%)');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('Positive = fewer faults · Negative = worse than baseline',fontsize=13);save(fig,'measured_improvement')
    fig,ax=plt.subplots(figsize=(8.5,4.5),constrained_layout=True)
    for trace,color in (('GCC','#2674c6'),('SWIM','#793baf')):
        values=[r for r in summary if r['trace']==trace]
        ax.plot(frames,[float(r['inference_mean_us']) for r in values],marker='o',label=trace+' mean',color=color)
        ax.plot(frames,[float(r['inference_p95_us']) for r in values],linestyle='--',label=trace+' p95',color=color)
    ax.set_title('Measured CPU eviction-batch scoring latency');ax.set_xticks(frames);ax.set_xlabel('Resident pages scored (frames)')
    ax.set_ylabel('Microseconds per eviction decision');ax.grid(alpha=.2);ax.legend();save(fig,'inference_latency')
    text=['# Phase 2 — measured GRU page-replacement experiment','',
          'All existing Phase 1 code, original traces, processed CSVs, and results remain byte-identical. This report compares all policies on the same held-out test intervals; it does not reuse full-trace Phase 1 counts.', '',
          '## Architecture and training','',
          f"One shared PyTorch model, trained from scratch on GCC and SWIM. {config['parameter_count']:,} parameters: shared 8,192 × 12 embedding table, one GRU layer with 32 hidden units, and a 51 → 48 → 1 head with ReLU/Softplus. The output is log(1 + remaining next-use distance).",
          '', 'Each sequence is the latest 16 actual accesses, with hashed page IDs, recency, cumulative frequency, recent-64 frequency, previous inter-access distance, read/write flag, and seen-before flag. The candidate head also receives current recency and residency. All inputs are historical.', '',
          '70/15/15 chronological split per workload: steps 1–700,000 train; 700,001–850,000 validation; 850,001–1,000,000 test. Feature state and caches start empty for each partition/workload. Sequences never cross these boundaries.', '',
          f"Seed 42; AdamW 0.002; batch size 256; 12 epochs; checkpoint selected at epoch {config['selected_epoch']} by validation loss. 68,472 training candidate queries; 17,128 validation queries; 17,074 prediction-test queries. Replacement measurements use every one of the 150,000 test accesses per trace.", '',
          '## Selected-checkpoint prediction metrics','',
          'MAE/RMSE are in reference steps and cover uncensored observed targets only. Censored queries still contribute lower-bound loss. These are sampled prediction queries, not every test access.', '',
          '| Split | Workload | Loss | MAE | RMSE | Exact targets | Censored targets |',
          '|---|---|---:|---:|---:|---:|---:|']
    for r in metrics:
        if r['query_kind']=='all_queries':
            text.append(f"| {r['split']} | {r['workload']} | {float(r['loss']):.6f} | {float(r['mae']):,.2f} | {float(r['rmse']):,.2f} | {int(r['uncensored_examples']):,} | {int(r['censored_examples']):,} |")
    text+=['','## Complete replacement results','', '| Trace | Frames | Algorithm | Accesses | Hits | Faults | Hit rate | Fault rate |','|---|---:|---|---:|---:|---:|---:|---:|']
    for r in rows:text.append(f"| {r['trace']} | {r['frames']} | {r['algorithm']} | {int(r['total_memory_accesses']):,} | {int(r['page_hits']):,} | {int(r['page_faults']):,} | {100*float(r['hit_rate']):.4f}% | {100*float(r['page_fault_rate']):.4f}% |")
    text+=['','## Measured improvements and inference latency','',
           '| Trace | Frames | vs FIFO | vs LRU | vs LFU | Extra faults vs OPT | OPT gap (pp) | Mean scoring (µs) | p95 (µs) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        text.append(f"| {r['trace']} | {r['frames']} | {float(r['improvement_vs_fifo_percent']):+.2f}% | {float(r['improvement_vs_lru_percent']):+.2f}% | {float(r['improvement_vs_lfu_percent']):+.2f}% | {int(r['gap_to_opt_faults']):,} | {float(r['gap_to_opt_percentage_points']):.3f} | {float(r['inference_mean_us']):.2f} | {float(r['inference_p95_us']):.2f} |")
    text+=['', 'Improvement = 100 × (baseline faults − GRU-AI faults) / baseline faults. Positive is better; negative is worse. OPT is the theoretical oracle, and all GRU-AI fault counts exceed it.', '',
           'Latency is measured per eviction batch on CPU, one thread, including feature construction, model forward, conversion and victim selection. It excludes historical updates on all other accesses. Ten fixed dummy forward warmups were excluded. Exact platform, timings and total scoring time are saved in CSV/JSON.', '',
           '## What the results show','',
           '- GRU-AI beats LRU at 4, 8, and 16 frames for both workloads (six of ten configurations). It loses to LRU at 32 and 64 frames on both.',
           '- GRU-AI beats FIFO in nine of ten configurations; SWIM at 64 frames is worse by 2.64%.',
           '- GRU-AI beats the specified cumulative-frequency LFU variant in all ten configurations.',
           '- The largest LRU gain is 22.15% on SWIM at 8 frames. The worst LRU comparison is SWIM at 64 frames: 47.40% more faults.',
           '- No test-based retraining or hyperparameter selection was performed after these measurements. The negative findings are retained.', '',
           '## Limitations','',
           'Single-seed, within-workload evaluation only; no confidence intervals or cross-program generalization claim. Long-tailed next-use distances produce high raw MAE/RMSE. Training uses regression in log-distance space, which does not directly optimize pairwise eviction ranking or fault counts. Shadow-LRU resident sampling differs from the learned policy’s later resident distribution. This can explain some performance mismatch, but the experiment does not establish a causal explanation.', '',
           'Other limitations: 16-access context; hash collisions in page embeddings; 100,000-step horizon and feature clipping; ignored censored targets in MAE/RMSE; cold-start partition resets; CPU overhead; cumulative LFU is only one LFU variant. No frontend or dashboard was added.', '',
           '## Artifacts','',
           'See [complete methodology](../../README_PHASE2.md) and [exact created-file inventory](FILES_CREATED.md).', '',
           '![Algorithm comparison](plots/algorithm_comparison.png)', '',
           '![Measured improvement](plots/measured_improvement.png)', '',
           '![Training metrics](plots/training_metrics.png)', '',
           '![Inference latency](plots/inference_latency.png)']
    (out/'REPORT.md').write_text('\n'.join(text)+'\n')
    print('Reports and eight plot files saved.',flush=True)

if __name__=='__main__':produce(Path(__file__).resolve().parents[2])
