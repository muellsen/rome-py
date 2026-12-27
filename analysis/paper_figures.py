"""Rebuild every manuscript figure from verified numerical outputs.

No model fitting or timing occurs here. Numerical drivers and their manifests
remain unchanged. See analysis/README.md for the experiment-to-figure map.
"""
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/concomitant-huber-mpl')
import json
from string import ascii_lowercase
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pipeline import ROOT, OUT, capture, save, verify
from manuscript_results import CHECKS,resolve,verify_result

DEST = OUT / 'paper-figures'
CONFIG_PATH = ROOT / 'analysis/configs/figures.json'
CFG = json.loads(CONFIG_PATH.read_text())
C = CFG['colors']
NAMES = CFG['method_labels']
LS = CFG['line_styles']
MARKERS = CFG['markers']
INPUTS = []
OUTPUTS = []


def read(relative):
    path = OUT / resolve(relative)
    INPUTS.append(path)
    return json.loads(path.read_text())


def arrays(relative):
    path = OUT / resolve(relative)
    INPUTS.append(path)
    return np.load(path, allow_pickle=False)


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': CFG['font_size'],
        'axes.titlesize': CFG['font_size'] + 1, 'axes.titleweight': 'semibold',
        'axes.labelsize': CFG['font_size'], 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#747A80',
        'axes.linewidth': .65, 'axes.axisbelow': True,
        'grid.color': CFG['grid_color'], 'grid.linewidth': .65,
        'lines.linewidth': CFG['line_width'], 'lines.markersize': CFG['marker_size'],
        'lines.markeredgewidth': CFG['marker_edge_width'],
        'legend.frameon': False, 'legend.fontsize': CFG['font_size'] - 1,
        'xtick.labelsize': CFG['font_size'] - 1, 'ytick.labelsize': CFG['font_size'] - 1,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white',
    })


def panel(ax, letter, title):
    ax.set_title(f'{letter}   {title}', loc='left', pad=11)
    ax.grid(axis='y', which='major')
    ax.tick_params(length=3, width=.65)


def export(fig, name):
    for extension in ('pdf', 'png'):
        path = DEST / f'{name}.{extension}'
        fig.savefig(path, dpi=CFG['raster_dpi'], bbox_inches='tight',
                    metadata={'Creator': 'rome-py reproducible figure workflow'} if extension == 'pdf' else None)
        OUTPUTS.append(path)
    plt.close(fig)


def legend(fig, handles, labels, columns):
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 0),
               ncol=columns, handlelength=2.2, columnspacing=1.6)


def timing_component(record, component):
    total=float(record['cpu_seconds'])
    lad=float(record.get('boundary_lp_cpu_seconds',0.))
    if not 0<=lad<=total:
        raise ValueError('Invalid recorded CPU time partition')
    return total-lad if component=='huber' else lad


def simulation(component='huber'):
    data = read('figure1-complete/summary.json')
    quality = {r['case']: r['methods'] for r in read('figure1-complete/accuracy.json')['results']}
    dims = data['configuration']['dimensions']
    reps = data['configuration']['replications']
    path_length = data['configuration']['path_length']
    rows = data['results']
    if len(rows) != len(dims) * len(data['configuration']['designs']) * reps:
        raise ValueError('Incomplete simulation grid')
    fig, axes = plt.subplots(2, 2, figsize=(CFG['width_inches'], CFG['figure1_height_inches']))
    fig.subplots_adjust(left=.09, right=.99, bottom=CFG['figure1_bottom'], top=.93,
                        hspace=CFG['figure1_hspace'], wspace=CFG['figure1_wspace'])
    names = ['Compound Gaussian', r'Autoregressive $t_2$', 'Contaminated autoregressive', 'Block autoregressive']
    sample_sizes = sorted({n for n, p in dims})
    x = np.arange(len(dims)) + CFG['figure1_group_gap'] * np.array([sample_sizes.index(n) for n, p in dims])
    methods = [('rome', NAMES['original'], C['original'], MARKERS['original'], -.16),
               ('fixed', NAMES['fixed'], C['fixed'], MARKERS['fixed'], 0),
               ('joint', NAMES['joint'], C['joint'], MARKERS['joint'], .16)]
    if component=='lad':
        methods=[('joint',NAMES['joint']+' boundary solves',C['joint'],MARKERS['joint'],0)]
    for ax, design, title, letter in zip(axes.flat, data['configuration']['designs'], names, ascii_lowercase):
        for method, label, color, marker, offset in methods:
            mean, sd, approximate = [], [], []
            for n, p in dims:
                group = [r for r in rows if r['design'] == design and r['n'] == n and r['p'] == p]
                if len(group) != reps or any(r['methods'][method]['returned_points'] != path_length for r in group):
                    raise ValueError('Cannot plot an incomplete path as a complete path')
                times = [timing_component(r['methods'][method],component) for r in group]
                mean.append(np.mean(times)); sd.append(np.std(times, ddof=1))
                approximate.append(component=='huber' and method != 'rome' and any(not quality[r['case']][method]['strict_complete'] for r in group))
            for group_index, n in enumerate(sample_sizes):
                indices = np.array([i for i, (nn, p) in enumerate(dims) if nn == n])
                ax.errorbar((x + offset)[indices], np.asarray(mean)[indices],
                            yerr=np.asarray(sd)[indices], color=color, marker=marker,
                            capsize=2, elinewidth=1.0,
                            label=label if group_index == 0 else '_nolegend_',
                            markersize=CFG['marker_size'],
                            linestyle=LS[{'rome':'original','fixed':'fixed','joint':'joint'}[method]],
                            markeredgecolor=color, markeredgewidth=CFG['marker_edge_width'])
            mask = np.asarray(approximate)
            ax.scatter((x + offset)[mask], np.asarray(mean)[mask], marker=marker,
                       s=CFG['marker_size']**2, facecolor='white', edgecolor=color,
                       linewidth=CFG['marker_edge_width'],zorder=5)
        for group in range(1, len(sample_sizes)):
            ax.axvline((x[group * 3 - 1] + x[group * 3]) / 2, color=CFG['grid_color'], lw=.8)
        ax.set(yscale='log' if component=='huber' else 'linear',
               ylabel='Huber CPU time (s)' if component=='huber' else 'Boundary CPU time (s)',xticks=x)
        if component=='lad':ax.set_ylim(bottom=0)
        ax.set_xticklabels([str(p) for n, p in dims], rotation=CFG['figure1_tick_rotation'], ha='center', fontsize=8)
        for n in sample_sizes:
            xx = np.mean(x[[i for i, (nn, p) in enumerate(dims) if nn == n]])
            ax.text(xx, CFG['figure1_sample_label_y'], f'$n={n}$', ha='center', transform=ax.get_xaxis_transform(), fontsize=9)
        panel(ax, letter, title)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend(fig, handles, labels, 3 if component=='huber' else 1)
    fig.text(.5, CFG['figure1_xlabel_y'], 'Predictors p within sample-size groups', ha='center', fontsize=9)
    export(fig, 'rome-timing' if component=='huber' else 'rome-lad-timing')


def timing_decomposition():
    data=read('figure1-complete/summary.json');records=[];summary=[]
    for row in data['results']:
        for method in ('rome','fixed','joint'):
            r=row['methods'][method]
            records.append(dict(case=row['case'],design=row['design'],n=row['n'],p=row['p'],
                seed=row['seed'],method=NAMES[{'rome':'original','fixed':'fixed','joint':'joint'}[method]],
                total_cpu_seconds=float(r['cpu_seconds']),
                huber_cpu_seconds=timing_component(r,'huber'),
                lad_cpu_seconds=timing_component(r,'lad'),
                boundary_lp_calls=int(r.get('boundary_lp_calls',0))))
    for design in data['configuration']['designs']:
        for n,p in data['configuration']['dimensions']:
            for method in dict.fromkeys(r['method'] for r in records):
                rr=[r for r in records if (r['design'],r['n'],r['p'],r['method'])==(design,n,p,method)]
                entry=dict(design=design,n=n,p=p,method=method,replications=len(rr))
                for component in ('huber','lad','total'):
                    values=[r[component+'_cpu_seconds'] for r in rr]
                    entry[component+'_mean_seconds']=float(np.mean(values))
                    entry[component+'_sd_seconds']=float(np.std(values,ddof=1))
                summary.append(entry)
    path=DEST/'rome-timing-components.json'
    path.write_text(json.dumps(dict(definition='Huber CPU = total prepared-path CPU minus recorded LAD-lasso boundary CPU. Includes Huber updates, internal checks and remaining path bookkeeping. No datasets or penalties are removed.',cases=records,summary=summary),indent=2)+'\n')
    OUTPUTS.append(path)
    path=DEST/'rome-timing-components.tsv';keys=list(records[0])
    path.write_text('\t'.join(keys)+'\n'+'\n'.join('\t'.join(str(r[k]) for k in keys) for r in records)+'\n')
    OUTPUTS.append(path)


def scaling():
    data = read('revision-r4-pr60/scaling.json')
    rows = data['results']; methods = data['configuration']['methods']
    fig, axes = plt.subplots(1, 2, figsize=(CFG['width_inches'], CFG['one_row_height_inches']))
    fig.subplots_adjust(left=.1, right=.98, bottom=.25, top=.86, wspace=.35)
    labels = [NAMES[key] for key in ('joint','path','dr')]
    colors = [C['joint'], C['path'], C['dr']]
    for ax, variable, letter in zip(axes, ['n', 'p'], ascii_lowercase):
        dims = sorted(v for v in data['configuration']['dimensions'] if (v[1] == 2*v[0] if variable == 'n' else v[0] == 100))
        ax_values=[]
        for method, label, color, marker in zip(methods, labels, colors, [MARKERS[k] for k in ('joint','path','dr')]):
            xx, yy, low, high = [], [], [], []
            for n, p in dims:
                common = set.intersection(*[{(r['seed'], r['repeat']) for r in rows
                    if r['n'] == n and r['p'] == p and r['method'] == m and r['qualified']} for m in methods])
                values = np.array([1000*r['solve_seconds'] for r in rows if r['n'] == n and r['p'] == p
                    and r['method'] == method and r['qualified'] and (r['seed'], r['repeat']) in common])
                if not len(values):
                    raise ValueError('No common accurate repetitions for a plotted scaling setting')
                ax_values.extend(values)
                xx.append(n if variable == 'n' else p); yy.append(np.median(values))
                low.append(yy[-1] - min(values)); high.append(max(values) - yy[-1])
            ax.errorbar(xx, yy, yerr=[low, high], marker=marker, color=color,
                        capsize=3, elinewidth=1.0, label=label,
                        linestyle=LS[{'MM-CD':'joint','Path-Alg-eps0':'path','DR-balanced':'dr'}[method]],
                        markersize=CFG['marker_size'])
        ax.set(xscale='log', yscale='log', ylabel='Computation time (ms)',
               xlabel='Sample size n' if variable == 'n' else 'Predictors p')
        ax.set_ylim(bottom=min(ax.get_ylim()[0],CFG['r4_errorbar_lower_padding']*min(ax_values)))
        ticks = sorted({n if variable == 'n' else p for n,p in dims})
        ax.set_xticks(ticks, [str(v) for v in ticks]); ax.minorticks_off()
        panel(ax, letter, '$p=2n$' if variable == 'n' else '$n=100$')
    handles, labels = axes[0].get_legend_handles_labels(); legend(fig, handles, labels, 3)
    export(fig, 'r4-scaling')


def trajectories():
    d = arrays('revision-r4-pr60/trajectory.npz')
    b, s = d['path_beta'], float(d['path_sigma'])
    selected = np.argsort(abs(b))[-CFG['selected_coefficient_count']:]
    colors = CFG['coefficient_colors']
    fig, axes = plt.subplots(2, 2, figsize=(CFG['width_inches'], CFG['two_row_height_inches']))
    fig.subplots_adjust(left=.1, right=.98, bottom=.15, top=.93, hspace=.55, wspace=.35)
    traces = [('cd', np.arange(len(d['cd_sigma'])), NAMES['joint'], C['joint']),
              ('dr', d['dr_iteration'], NAMES['dr'], C['dr'])]
    for ax, (key, steps, title, method_color), letter in zip(axes[0], traces, ascii_lowercase):
        for index,(j,color) in enumerate(zip(selected,colors)):
            ax.plot(steps,d[key+'_beta'][:,j],color=color,
                    linestyle=CFG['coefficient_line_styles'][index],
                    marker=CFG['coefficient_markers'][index],
                    markevery=max(1,len(steps)//CFG['curve_marker_count']),markersize=4,
                    label=f'$\\beta_{{{j+1}}}$')
            ax.axhline(b[j], color=color, ls=':', lw=.85, alpha=.7)
        ax.set(ylabel='Coefficient', xlabel='Iteration'); panel(ax, letter, title)
    for key, steps, title, color in traces:
        axes[1,0].plot(steps,d[key+'_sigma'],color=color,label=title,
                       linestyle=LS['joint' if key=='cd' else 'dr'],
                       marker=MARKERS['joint' if key=='cd' else 'dr'],
                       markevery=max(1,len(steps)//CFG['curve_marker_count']))
        errors = np.linalg.norm(d[key+'_beta']-b, axis=1) + abs(d[key+'_sigma']-s)
        axes[1,1].semilogy(steps,np.maximum(errors,CFG['convergence_display_floor']),color=color,label=title,
                          linestyle=LS['joint' if key=='cd' else 'dr'],
                          marker=MARKERS['joint' if key=='cd' else 'dr'],
                          markevery=max(1,len(steps)//CFG['curve_marker_count']))
    axes[1,0].axhline(s, color=C['original'], ls=':', lw=1)
    axes[1,0].set(ylabel=r'$\sigma$', xlabel='Iteration'); panel(axes[1,0], 'c', 'Scale')
    axes[1,1].set(ylabel='Distance to solution', xlabel='Iteration'); panel(axes[1,1], 'd', 'Joint convergence')
    for ax in axes.flat:
        ax.set_xscale('symlog', linthresh=CFG['symlog_linear_iterations'])
        ax.set_xlim(left=0)
    axes[0,0].legend(ncol=3, fontsize=8, loc='best')
    handles, labels = axes[1,0].get_legend_handles_labels(); legend(fig, handles, labels, 2)
    export(fig, 'r4-trajectory')


def prediction():
    fig, flat_axes = plt.subplots(1, 2, figsize=(CFG['width_inches'], CFG['one_row_height_inches']))
    fig.subplots_adjust(left=.1, right=.98, bottom=.25, top=.86, wspace=.35)
    axes = np.array([flat_axes])
    for row, (name, title) in enumerate([('Glass', 'Glass')]):
        folder = f'optimized-real/{name}/split-{CFG["prediction_split"]:02d}'
        d = arrays(folder+'/evaluation.npz'); info = read(folder+'/result.json')
        fractions = np.array(info['configuration']['fractions'])
        all_values = [d['test_y']]
        for method, label, color, marker in [('rome', NAMES['fixed'], C['fixed'], MARKERS['fixed']), ('joint', NAMES['joint'], C['joint'], MARKERS['joint'])]:
            valid = d[method+'_eligible'].all(0)
            losses = d[method+'_cv_loss'][:, valid] / float(d['y_scale'])**2
            mean = np.mean(losses, axis=0)
            se = np.std(losses, axis=0, ddof=1)/np.sqrt(info['configuration']['folds'])
            axes[row,0].plot(fractions[valid],mean,color=color,label=label,
                             linestyle=LS['fixed' if method=='rome' else 'joint'],marker=marker,
                             markevery=max(1,sum(valid)//CFG['curve_marker_count']))
            axes[row,0].fill_between(fractions[valid], mean-se, mean+se, color=color, alpha=CFG['band_alpha'], lw=0)
            axes[row,0].axvline(info['methods'][method]['fraction'], color=color, ls=':', lw=1)
            pred = d[method+'_prediction']; all_values.append(pred)
            axes[row,1].scatter(d['test_y'], pred, s=25, facecolor='none' if method == 'rome' else color,
                                edgecolor=color, marker=marker, alpha=CFG['scatter_alpha'], linewidth=.8, label=label)
        values = np.concatenate(all_values); low, high = min(values), max(values)
        pad = (high-low)*CFG['prediction_padding_fraction']
        axes[row,1].plot([low-pad,high+pad], [low-pad,high+pad], color=C['original'], lw=1, ls=':')
        axes[row,1].set(xlim=(low-pad,high+pad), ylim=(low-pad,high+pad),
                         xlabel='Observed response', ylabel='Predicted response')
        axes[row,1].set_aspect('equal', adjustable='box')
        axes[row,0].set(xscale='log', xlabel=r'Relative penalty $\lambda/\lambda_{\max}$', ylabel='Cross-validation error')
        panel(axes[row,0], ascii_lowercase[2*row], title+' · cross-validation')
        panel(axes[row,1], ascii_lowercase[2*row+1], title+' · prediction')
    handles, labels = axes[0,0].get_legend_handles_labels(); legend(fig, handles, labels, 2)
    export(fig, 'real-data')


def adaptive():
    summary = read('adahuber/summary.json'); config = summary['configuration']
    cases = summary['cases']
    table = ['| Method | Fit CPU (ms) | $\\lVert\\Delta\\beta\\rVert_\\infty$ | $\\lvert\\Delta\\sigma\\rvert$ |',
             '|:--|--:|--:|--:|']
    def scientific(value):
        mantissa, exponent = f'{value:.2e}'.split('e')
        return '$'+mantissa+r'\times10^{'+str(int(exponent))+'}$'
    for key, label in [('cd',NAMES['joint']), ('native',NAMES['adaptive']), ('adapted',NAMES['matched'])]:
        rr = [r for case in cases for r in case['results'] if r['method'] == key]
        count = sum(all(r['qualified'] for r in case['results'] if r['method'] == key) for case in cases)
        maximum = lambda name: scientific(max(r[name] for r in rr))
        table.append(f"| {method_cell(label)} | {1000*np.median([r['cpu_seconds'] for r in rr]):.2f} | {maximum('beta_difference')} | {maximum('scale_difference')} |")
    table_path = DEST/'adaptive-results.qmd'
    table_path.write_text('\n'.join(table)+'\n')
    OUTPUTS.append(table_path)
    # The summary stores full case records, not derived plotting estimates.
    fig, axes = plt.subplots(1, 3, figsize=(CFG['width_inches'], CFG['one_row_height_inches']))
    fig.subplots_adjust(left=.08, right=.99, bottom=.3, top=.86, wspace=.45)
    styles = [('native', NAMES['adaptive'], C['original'], 'x'),
              ('adapted', NAMES['matched'], C['path'], MARKERS['path'])]
    times = {key: [] for key in ('cd','native','adapted')}
    for result in cases:
        folder = f"adahuber/seed-{result['seed']}-fraction-{result['fraction']:g}"
        d = arrays(folder+'/solutions.npz')
        for method, label, color, marker in styles:
            axes[0].scatter(d['reference'][:-1], d[method][:-1], color=color, marker=marker, s=22, alpha=CFG['scatter_alpha'])
            axes[1].scatter(d['reference'][-1], d[method][-1], color=color, marker=marker, s=30)
        for r in result['results']: times[r['method']].append(1000*r['cpu_seconds'])
    for ax in axes[:2]:
        low = min(ax.get_xlim()[0], ax.get_ylim()[0]); high = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([low,high], [low,high], color=C['original'], ls=':', lw=1)
        ax.set(xlim=(low,high), ylim=(low,high)); ax.set_aspect('equal', adjustable='box')
    axes[0].set(xlabel='Reference coefficient', ylabel='Estimated coefficient')
    axes[1].set(xlabel='Reference scale', ylabel='Estimated scale')
    for i, (key, label, color) in enumerate([('cd',NAMES['joint'],C['joint']),('native',NAMES['adaptive'],C['original']),('adapted',NAMES['matched'],C['path'])]):
        values = np.array(times[key]); offsets = np.linspace(-.10,.10,len(values))
        axes[2].scatter(i+offsets, values, s=16, alpha=CFG['scatter_alpha'], color=color)
        axes[2].plot([i-.18,i+.18], [np.median(values)]*2, color=color, lw=2.5)
    axes[2].set(yscale='log', ylabel='CPU time (ms)', xticks=range(3), xticklabels=[NAMES['joint'].replace(' CD','\nCD'), NAMES['adaptive'].replace(' adaHuber','\nadaHuber'), NAMES['matched'].replace(' adaptation','\nadaptation')])
    for ax, letter, title in zip(axes, ascii_lowercase, ['Coefficients','Scale','Computation']): panel(ax,letter,title)
    handles = [Line2D([],[],ls='',marker=marker,color=color,label=label) for key,label,color,marker in styles]
    legend(fig, handles, [h.get_label() for h in handles], 2)
    export(fig, 'adaptive-agreement')
    result = next(r for r in cases if r['fraction'] == CFG['adaptive_trace_fraction'])
    folder = f"adahuber/seed-{result['seed']}-fraction-{result['fraction']:g}"
    d = arrays(folder+'/solutions.npz'); cd = arrays(folder+'/cd-trace.npz')
    path = OUT/folder/'r-trace.tsv'; INPUTS.append(path); rt = np.loadtxt(path,skiprows=1)
    fig, axes = plt.subplots(1,2,figsize=(CFG['width_inches'],CFG['one_row_height_inches']))
    fig.subplots_adjust(left=.1,right=.98,bottom=.25,top=.86,wspace=.35)
    for label,B,S,color,role in [(NAMES['joint'],cd['beta'],cd['sigma'],C['joint'],'joint'),
                               (NAMES['matched'],rt[:,1:],rt[:,0],C['path'],'path')]:
        steps=np.arange(len(S))
        axes[0].semilogy(steps,np.maximum(np.max(abs(B-d['reference'][:-1]),axis=1),CFG['convergence_display_floor']),color=color,label=label,linestyle=LS[role],marker=MARKERS[role],
                         markevery=max(1,len(steps)//CFG['curve_marker_count']))
        axes[1].semilogy(steps,np.maximum(abs(S-d['reference'][-1]),CFG['convergence_display_floor']),color=color,label=label,linestyle=LS[role],marker=MARKERS[role],
                         markevery=max(1,len(steps)//CFG['curve_marker_count']))
    axes[0].set(ylabel=r'$\|\beta-\widehat\beta\|_\infty$',xlabel='Iteration')
    axes[1].set(ylabel=r'$|\sigma-\widehat\sigma|$',xlabel='Iteration')
    for ax,letter,title in zip(axes,ascii_lowercase,['Coefficient convergence','Scale convergence']): panel(ax,letter,title)
    handles,labels=axes[0].get_legend_handles_labels();legend(fig,handles,labels,2)
    export(fig,'adaptive-trajectory')


def tables():
    specifications = {
        'optimized-real/results.qmd': ('prediction-results.qmd', {}),
        'optimized-paper/amp-matched.qmd': ('amp-results.qmd', {'| CD |': '| '+NAMES['joint']+' |'}),
        'optimized-paper/rome-completion.qmd': ('simulation-accuracy.qmd', {
            '`rome` paths': NAMES['original']+' paths',
            'Fixed Python certified points': NAMES['fixed']+' accurate points',
            'Joint Python certified points': NAMES['joint']+' accurate points',
            'Joint gap': NAMES['joint']+' gap'}),
        'revision-r4-pr60/results.qmd': ('r4-results.qmd', {
            'CD ms': NAMES['joint'], 'Path-Alg ms': NAMES['path'],
            'DR ms': NAMES['dr'], 'Qualified (of 6)': 'Accurate (of 6)'}),
        'python-scale-timing/results.qmd': ('paired-results.qmd', {
            'Fixed CPU ms': NAMES['fixed']+' (ms)', 'Joint CPU ms': NAMES['joint']+' (ms)',
            'Joint/fixed': 'Time ratio', 'Qualified pairs': 'Accurate pairs'}),
        'adahuber/solutions.qmd': ('adaptive-solutions.qmd', {
            'CD scale': NAMES['joint']+' scale', 'Adapter scale': NAMES['matched']+' scale',
            'Penalty fraction': r'$\lambda_{0k}^{\rm ada}/\Lambda_{\rm ada}$',
            'Maximum coefficient difference': r'$\lVert\Delta\beta\rVert_\infty$',
            'Relative objective difference': 'Relative objective gap'}),
        'scale-strategies/results.qmd': ('scale-update-results.qmd', {
            'Fixture': 'Design', 'Update': 'Scale update', 'Qualified': 'Accurate',
            '| mm |': '| MM |', '| exact |': '| Scalar root |', '| prox |': '| Joint prox |'}),
        'scale-path-benchmark/results.qmd': ('scale-path-results.qmd', {}),
    }
    for source, (filename, replacements) in specifications.items():
        path = OUT/resolve(source)
        INPUTS.append(path)
        text = path.read_text()
        for original, replacement in replacements.items():
            text = text.replace(original, replacement)
        def table(rows):
            return '\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n'
        rows=[[cell.strip() for cell in line.strip().strip('|').split('|')] for line in text.splitlines() if line.startswith('|')]
        if filename=='prediction-results.qmd':
            import re
            if len(rows[0])==3:
                rows=[rows[0],[':--','--:','--:']]+[[r[0],r[1],re.sub(r'[0-9]+\.[0-9]+',lambda m:f'{float(m[0]):.1f}',r[2])] for r in rows[2:]]
            else:rows=[['Method','Test normalized MSE','Nonzero coefficients'],[':--','--:','--:']]+[[r[1],r[3],re.sub(r'[0-9]+\.[0-9]+',lambda m:f'{float(m[0]):.1f}',r[4])] for r in rows[2:] if r[0]=='Glass']
        elif filename=='r4-results.qmd':
            rows=[['Method','Time (ms)','$n$','$p$'],[':--','--:','--:','--:']]+[[method,r[column],r[0],r[1]] for r in rows[2:] for method,column in [(NAMES['joint'],2),(NAMES['path'],3),(NAMES['dr'],4)]]
        elif filename=='paired-results.qmd':
            rows=[['Method','CPU (ms)','Design $(n,p)$'],[':--','--:',':--']]+[[method,r[column],r[0]] for r in rows[2:] for method,column in [(NAMES['fixed'],1),(NAMES['joint'],2)]]
        elif filename=='scale-update-results.qmd':
            rows=[['Method','CPU (ms)','Design','Scale update','Sweeps'],[':--','--:',':--',':--','--:']]+[[NAMES['joint'],r[2],r[0],r[1],r[3]] for r in rows[2:]]
        elif filename=='scale-path-results.qmd':
            rows=[['Method','CPU (s)','Design','$(n,p)$','Scale update'],[':--','--:',':--',':--',':--']]+[[NAMES['joint'],r[column],r[0],r[1],update] for r in rows[2:] for update,column in [('MM',4),('Scalar root',5)]]
        text=table(rows)
        target = DEST/filename
        target.write_text(text)
        OUTPUTS.append(target)


def riboflavin():
    result=read('riboflavin-prediction-refined/summary.json')
    d=arrays('riboflavin-prediction-refined/data.npz')
    methods=[('fixed',NAMES['fixed'],C['fixed'],MARKERS['fixed']),('joint',NAMES['joint'],C['joint'],MARKERS['joint'])]
    def write_table(name,rows):
        path=DEST/name
        path.write_text('\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n')
        OUTPUTS.append(path)
    rows=[['Method','CPU (ms)','Test normalized MSE','Nonzero coefficients'],[':--','--:','--:','--:']]
    for key,label,color,marker in methods:
        r=next(r for r in result['metrics'] if r['method']==key)
        rows.append([label,f"{r['cpu_ms']:.2f}",f"{r['normalized_test_mse']:.3f}",str(r['nonzero'])])
    write_table('riboflavin-results.qmd',rows)
    rows=[['Method','CPU (ms)',r'$\lVert\Delta\beta\rVert_\infty$',r'$\lvert\Delta\sigma\rvert$'],[':--','--:','--:','--:']]
    matched=next(row for row in result['amp_checks'] if row['case']=='previous_common')
    if not matched['accurate']:raise ValueError('Revised AMP fails the matched comparison')
    rows.append([NAMES['joint'],f"{matched['cd_cpu_ms']:.2f}",'$0$','$0$'])
    rows.append([NAMES['amp'],f"{matched['cpu_ms']:.2f}",
                 f"${matched['maximum_beta_difference']:.2g}$",f"${matched['scale_difference']:.2g}$"])
    import re
    text='\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n'
    text=re.sub(r'([0-9.]+)e-([0-9]+)',lambda m:m[1]+r'\times10^{-'+str(int(m[2]))+'}',text)
    path=DEST/'riboflavin-agreement.qmd';path.write_text(text);OUTPUTS.append(path)
    fig,axes=plt.subplots(2,2,figsize=(CFG['width_inches'],CFG['two_row_height_inches']))
    fig.subplots_adjust(left=.1,right=.98,bottom=.15,top=.93,hspace=.55,wspace=.4)
    for key,label,color,marker in methods[:2]:
        scores=d[key+'_cv_loss']/float(d['y_scale'])**2
        valid=np.isfinite(scores).all(0)
        if not valid.all():raise ValueError('Incomplete riboflavin CV curve')
        mean=np.average(scores[:,valid],axis=0,weights=[len(d[f'fold{k}_validation']) for k in range(result['configuration']['folds'])])
        se=np.std(scores[:,valid],axis=0,ddof=1)/np.sqrt(result['configuration']['folds'])
        axes[0,0].plot(d['fractions'][valid],mean,color=color,label=label,
                       linestyle=LS[key],marker=marker,
                       markevery=max(1,sum(valid)//CFG['curve_marker_count']))
        axes[0,0].fill_between(d['fractions'][valid],mean-se,mean+se,color=color,alpha=CFG['band_alpha'],lw=0)
        axes[0,0].axvline(result['selection'][key]['fraction'],color=color,ls=':',lw=1)
        if not valid.all():
            axes[0,0].plot(d['fractions'][~valid],
                           np.full(sum(~valid),CFG['riboflavin_missing_cv_y']),
                           transform=axes[0,0].get_xaxis_transform(),
                           linestyle='none',marker='x',color=color,clip_on=False)
    axes[0,0].set(xscale='log',xlabel=r'Relative penalty $\lambda/\lambda_{\max}$',ylabel='Cross-validation error')
    panel(axes[0,0],'a','Penalty selection')
    genes=sorted(result['selected_genes'],key=lambda g:abs(g['coefficient']))[-CFG['riboflavin_displayed_genes']:]
    axes[0,1].barh(range(len(genes)),[g['coefficient'] for g in genes],color=C['joint'],height=.65)
    axes[0,1].set(yticks=range(len(genes)),yticklabels=[g['gene'].replace('_at','').replace('_r','') for g in genes],xlabel='Standardized coefficient')
    axes[0,1].axvline(0,color=C['original'],lw=.7);axes[0,1].tick_params(axis='y',labelsize=8)
    panel(axes[0,1],'b','Largest selected coefficients')
    for ax,split,letter,title in [(axes[1,0],'train','c','Training observations'),(axes[1,1],'test','d','Held-out observations')]:
        observed=d[split+'_y'];values=[observed]
        for key,label,color,marker in methods:
            predicted=d[key+'_'+split+'_prediction'];values.append(predicted)
            ax.scatter(observed,predicted,marker=marker,s=32,facecolors='none' if key=='fixed' else color,
                       edgecolors=color,linewidths=1.1,alpha=CFG['scatter_alpha'],label=label)
        values=np.concatenate(values);lo,hi=min(values),max(values);pad=(hi-lo)*CFG['prediction_padding_fraction']
        ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color=C['original'],ls=':',lw=1)
        ax.set(xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad),xlabel='Observed log riboflavin',ylabel='Predicted log riboflavin')
        ax.set_aspect('equal',adjustable='box');panel(ax,letter,title)
    handles,labels=axes[1,0].get_legend_handles_labels();legend(fig,handles,labels,2)
    export(fig,'riboflavin')


def method_cell(label):
    return r"`\begingroup\small\mbox{`{=latex}"+label+r"`}\endgroup`{=latex}"


def adaptive_example_table():
    data=read('adaptive-huber-example/summary.json')
    rows=[['Method','Error distribution',r'$\ell_2$ coefficient error','Fit CPU (ms)','Tuning CPU (s)'],
          [':--',':--','--:','--:','--:']]
    for noise in data['configuration']['noise']:
        for method,label in [('joint',NAMES['joint']),('adaptive',NAMES['adaptive_paper']),('ols',NAMES['ols'])]:
            rr=[r for r in data['results'] if r['method']==method and r['noise']==noise]
            errors=[r['l2_error'] for r in rr]
            tuning=f"{np.median([r['tuning_cpu_ms'] for r in rr])/1000:.4f}" if method=='adaptive' else '—'
            rows.append([method_cell(label),noise,
                         f'{np.mean(errors):.3f} ({np.std(errors,ddof=1):.3f})',
                         f"{np.median([r['cpu_ms'] for r in rr]):.3f}",tuning])
    path=DEST/'adaptive-example.qmd'
    path.write_text('\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n');OUTPUTS.append(path)



def adaptive_highdim_table():
    data=read('native-adaptive-comparison/summary.json')
    repetitions=data['configuration']['replications']
    if not data.get('complete') or len(data['results'])!=2*repetitions:
        raise ValueError('Native Adaptive Huber table requires the complete paired comparison')
    for method in ('joint','adaptive'):
        if {r['replication'] for r in data['results'] if r['method']==method}!=set(range(repetitions)):
            raise ValueError('Missing paired dataset in native Adaptive Huber table')
    rows=[['Method',r'$\ell_2$ coefficient error','Prediction MSE','Nonzero coefficients','Fit CPU (ms)','Selection CPU (s)'],
          [':--','--:','--:','--:','--:','--:']]
    def mean_sd(values):
        return f'{np.mean(values):.3f} ({np.std(values,ddof=1):.3f})'
    for method,label in [('joint',NAMES['joint']),('adaptive',NAMES['adaptive_paper'])]:
        rr=[r for r in data['results'] if r['method']==method]
        cell=method_cell(label)
        rows.append([cell,mean_sd([r['l2_error'] for r in rr]),
                     mean_sd([r['prediction_mse'] for r in rr]),
                     f"{np.mean([r['support'] for r in rr]):.1f} ({np.std([r['support'] for r in rr],ddof=1):.1f})",
                     f"{np.median([r['cpu_ms'] for r in rr]):.2f}",
                     f"{np.median([r['tuning_cpu_ms'] for r in rr])/1000:.2f}"])
    path=DEST/'adaptive-highdim.qmd'
    path.write_text('\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n');OUTPUTS.append(path)
    text="All selected fits meet the coefficient tolerance, and the concomitant fits meet the scale tolerance. "
    if all(row['true_positives']==3 for row in data['results']):
        text+="Both methods retain all three nonzero population coefficients in every replication. "
    adaptive=[row for row in data['results'] if row['method']=='adaptive']
    joint=[row for row in data['results'] if row['method']=='joint']
    if np.mean([row['l2_error'] for row in joint]) < np.mean([row['l2_error'] for row in adaptive]):
        text+="Concomitant CD has a smaller mean coefficient error in these ten replications. "
    else:
        text+="Adaptive Huber has a smaller mean coefficient error in these ten replications. "
    if np.mean([row['support'] for row in joint])<np.mean([row['support'] for row in adaptive]):
        text+="Concomitant CD selects fewer additional variables on average. "
    text+="Selection times reflect different searches: Adaptive Huber considers 150 penalty--threshold pairs after preliminary Lasso calibration, whereas Concomitant CD considers 21 penalties with joint scale estimation. They therefore compare the specified procedures rather than isolated coefficient-update costs.\n"
    path=DEST/'adaptive-highdim-findings.qmd';path.write_text(text);OUTPUTS.append(path)


def distribution_summary_tables():
    """Medians and quartiles from the same paired results as main Tables 1--3."""
    summaries = {}

    def summary(values, expected_n, digits=3):
        values = np.asarray(values, dtype=float)
        if values.shape != (expected_n,) or not np.isfinite(values).all():
            raise ValueError('Distribution summaries require every declared finite result')
        q1, median, q3 = np.quantile(values, [.25, .5, .75], method='linear')
        return (f'{median:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]',
                dict(n=len(values), median=float(median), q1=float(q1), q3=float(q3),
                     minimum=float(values.min()), maximum=float(values.max())))

    def write(name, rows):
        path = DEST / (name + '.qmd')
        path.write_text('\n'.join('| '+' | '.join(row)+' |' for row in rows)+'\n')
        OUTPUTS.append(path)

    data = read('adaptive-huber-example/summary.json')
    rows = [['Method', 'Error distribution', r'$\ell_2$ coefficient error'],
            [':--', ':--', '--:']]
    for noise in data['configuration']['noise']:
        for method, label in [('joint', NAMES['joint']), ('adaptive', NAMES['adaptive_paper']), ('ols', NAMES['ols'])]:
            values = [r['l2_error'] for r in data['results'] if r['noise']==noise and r['method']==method]
            cell, statistics = summary(values, data['configuration']['replications'])
            rows.append([method_cell(label), noise, cell])
            summaries['lowdim/'+noise+'/'+method] = statistics
    write('adaptive-example-quartiles', rows)

    data = read('native-adaptive-comparison/summary.json')
    rows = [['Method', 'Quantity', 'Median [first, third quartile]'],
            [':--', ':--', '--:']]
    for method, label in [('joint', NAMES['joint']), ('adaptive', NAMES['adaptive_paper'])]:
        rr = [r for r in data['results'] if r['method']==method]
        for key, quantity, digits in [('l2_error', r'$\ell_2$ coefficient error', 3),
                                      ('prediction_mse', 'Prediction MSE', 3),
                                      ('support', 'Nonzero coefficients', 2)]:
            cell, statistics = summary([r[key] for r in rr], data['configuration']['replications'], digits)
            rows.append([method_cell(label), quantity, cell])
            summaries['highdim/'+method+'/'+key] = statistics
    write('adaptive-highdim-quartiles', rows)

    data = read('optimized-real/summary.json')
    rr = [r for r in data['results'] if r['dataset']=='Glass']
    rows = [['Method', 'Quantity', 'Median [first, third quartile]'],
            [':--', ':--', '--:']]
    for method, label in [('rome', NAMES['fixed']), ('joint', NAMES['joint'])]:
        for key, quantity, digits in [('normalized_mse', 'Test normalized MSE', 3),
                                      ('nonzero', 'Nonzero coefficients', 2)]:
            cell, statistics = summary([r['methods'][method][key] for r in rr], data['configuration']['outer_repeats'], digits)
            rows.append([method_cell(label), quantity, cell])
            summaries['glass/'+method+'/'+key] = statistics
    write('glass-quartiles', rows)
    path = DEST/'distribution-summaries.json'
    save(dict(quantile_method='linear', summaries=summaries), path)
    OUTPUTS.append(path)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    # Verify the frozen numerical dependencies before reading any plotting data.
    for name in CHECKS:
        verify_result(name)
        INPUTS.append(OUT/name)
    style()
    tables()
    adaptive_example_table()
    adaptive_highdim_table()
    distribution_summary_tables()
    for function in (simulation, scaling, trajectories, prediction, adaptive, riboflavin):
        function()
        print('Generated:',function.__name__,flush=True)
    simulation('lad')
    timing_decomposition()
    save(capture(OUTPUTS,inputs=[CONFIG_PATH,*sorted(set(INPUTS))],configuration=CFG),DEST/'provenance.json')
    print('Verified numerical inputs and recorded all eight figures, timing components and display tables.')


if __name__ == '__main__':
    main()
