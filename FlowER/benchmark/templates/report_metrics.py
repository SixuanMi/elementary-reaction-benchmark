"""Render saved set metrics only; never generate predictions or alter candidates."""
import hashlib,json
from pathlib import Path
NAMES=['Hit','Recall','Acc','AllKnown']
def table_lines(summary):
    cols=[s for n in NAMES for s in (n,n+'_upper')]
    lines=['All values are percentages.','K\t'+'\t'.join(cols)]
    for r in summary['metrics']:lines.append(str(r['K'])+'\t'+'\t'.join(f'{100*r[k]:.4f}' for k in cols))
    return lines
def write_report(folder,summary):
    meta=summary['preparation'];split=meta.get('split','test')
    lines=[f'FlowER initial-R-conditioned full {split} evaluation','Checkpoint: '+meta['checkpoint'],f"N={summary['unique_R']} unique R; {summary['unique_directed_labels']} unique directed labels; {summary['raw_samples']} raw samples.",'One generation of50 raw samples per R, fixed initial R, single-step ODE, no beam search. The same candidate list is reused for all labels and all K.','Ranking: sample frequency descending then canonical SMILES ascending; no extra samples to fill K. Self-loops retained.',summary['normalization'],summary.get('invalid_serialization_diagnostics',{}).get('policy',''),'Recall=mean(h/d); Hit=mean(h>0); Acc=sum(h)/sum(d); AllKnown=mean(h=d).','Upper bounds: Recall=mean(min(K,d)/d); Hit=1; Acc=sum(min(K,d))/sum(d); AllKnown=mean(d<=K).','']+table_lines(summary)
    recovery=folder/'POSTPROCESSING_RECOVERY_COMPLETED.json'
    if recovery.exists():lines+=['','GPU inference completed; original job exited1 due to scoring. CPU scoring recovery exited0. Original native predictions unchanged; no resampling. AllKnown subsequently verified from the same saved candidate lists.']
    (folder/'EVALUATION_REPORT.txt').write_text('\n'.join(lines)+'\n')
def plot(folder,series,names=NAMES,comparison=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    ks=[r['K'] for _,s in series for r in s['metrics']][:7]
    colors=['#1767a6','#c45d24']
    for name in names:
        fig=plt.figure(figsize=(10,7.2),layout='constrained')
        grid=fig.add_gridspec(2,1,height_ratios=[4.8,1.45]);ax=fig.add_subplot(grid[0]);tabax=fig.add_subplot(grid[1]);tabax.axis('off')
        cells=[];labels=[];rowcolors=[]
        for (label,s),color in zip(series,colors):
            actual=[100*r[name] for r in s['metrics']];upper=[100*r[name+'_upper'] for r in s['metrics']]
            ax.plot(ks,actual,'-o',color=color,label=label,linewidth=2,markersize=5)
            ax.plot(ks,upper,'--s',color=color,alpha=.6,label=label+' upper bound',linewidth=1.6,markersize=4)
            cells.extend([[f'{x:.2f}%' for x in actual],[f'{x:.2f}%' for x in upper]])
            labels.extend([label,label+' upper']);rowcolors.extend([color,color])
        ax.set(xlim=(-.5,52.5),ylim=(-2,105),xticks=ks,yticks=range(0,101,20),xlabel='K (deduplicated candidates)',ylabel=name+' (%)')
        ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(axis='y',alpha=.2)
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.legend(loc='lower right',ncol=2 if len(series)>1 else 1,frameon=False,fontsize=9)
        ax.set_title('FlowER initial-R condition | '+name+'@K',loc='left',weight='bold',pad=34)
        subtitle='Checkpoint 825,000 | 50 samples per R | '+ ' ; '.join(f'{label}: {s["unique_R"]:,} R' for label,s in series)
        ax.text(0,1.025,subtitle,transform=ax.transAxes,fontsize=9,color='#555555')
        table=tabax.table(cellText=[[lab]+row for lab,row in zip(labels,cells)],colLabels=['Metric / K']+[str(k) for k in ks],cellLoc='center',colWidths=[.23]+[.11]*7,loc='center')
        table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.5)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor('#dddddd');cell.set_linewidth(.5)
            if r==0:cell.set_facecolor('#eef1f5');cell.set_text_props(weight='bold')
            elif c==0:cell.set_text_props(color=rowcolors[r-1])
        suffix='_test_vs_component_test' if comparison else '_at_K'
        for ext in ['png','pdf']:fig.savefig(folder/(name+suffix+'.'+ext),dpi=200)
        plt.close(fig)
def finish(folder):
    summary=json.loads((folder/'metrics_summary.json').read_text());write_report(folder,summary)
    test_path=summary['preparation'].get('comparison_test_run')
    if test_path:
        assert hashlib.sha256((Path(test_path)/'metrics_summary.json').read_bytes()).hexdigest()==summary['preparation']['comparison_test_metrics_sha256']
        test=json.loads((Path(test_path)/'metrics_summary.json').read_text())
        assert [r['K'] for r in test['metrics']]==[r['K'] for r in summary['metrics']]
        assert test['preparation']['checkpoint_sha256']==summary['preparation']['checkpoint_sha256']
        assert test['preparation']['samples_per_R']==summary['preparation']['samples_per_R']==50
        series=[('test',test),('component_test',summary)]
        plot(folder,series,comparison=True)
        lines=['FlowER checkpoint825000,50 samples/R, single-step ODE. Four set metrics and theoretical bounds.']
        for label,s in series:lines+=['',label+f': {s["unique_R"]} R, {s["unique_directed_labels"]} labels']+table_lines(s)
        (folder/'COMBINED_EVALUATION_REPORT.txt').write_text('\n'.join(lines)+'\n')
        (folder/'COMBINED_METRICS.json').write_text(json.dumps({label:{'unique_R':s['unique_R'],'unique_directed_labels':s['unique_directed_labels'],'metrics':s['metrics']} for label,s in series},indent=2)+'\n')
    else:plot(folder,[(summary['preparation'].get('split','test'),summary)])
