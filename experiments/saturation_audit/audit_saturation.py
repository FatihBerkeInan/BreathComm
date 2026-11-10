"""Audit raw channels; rail thresholds are diagnostics, never signal corrections."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
DATA=ROOT/'word_rounds_data_new/word_rounds_data'
PRIMARY=['P002','P003','P004','P005','P006__final_','P007','P008__fin_']
UPPER=(13580.,13632.);LOWER=(250.,290.)
CHANNELS=['resp_belt','emg','spiro_raw']


def runs(mask,t):
    if not len(mask):return []
    gap=np.diff(t)>.01
    starts=np.flatnonzero(mask&np.r_[True,(~mask[:-1])|gap])
    ends=np.flatnonzero(mask&np.r_[(~mask[1:])|gap,True])
    return [(int(a),int(b),float(t[b]-t[a]+1/1200)) for a,b in zip(starts,ends)]


def main():
    rows=[];episodes=[];word_rows=[];frames={}
    for path in sorted(DATA.glob('*/*/samples.csv')):
        meta=json.loads((path.parent/'session.json').read_text())
        if meta.get('source')!='serial':continue
        df=pd.read_csv(path,low_memory=False)
        t=df.source_time_s.to_numpy(float);word=df.phase.eq('word').to_numpy()
        if path.parent.parent.name in PRIMARY:frames[path.parent.parent.name]=df
        for channel in CHANNELS:
            x=df[channel].to_numpy(float)
            for scope,keep in [('whole_recording',np.ones(len(df),bool)),('word_only',word)]:
                if not keep.any():continue
                ceiling=(x>=UPPER[0])&(x<=UPPER[1])&keep
                floor=(x>=LOWER[0])&(x<=LOWER[1])&keep if channel=='resp_belt' else np.zeros(len(df),bool)
                top_runs=runs(ceiling,t);bottom_runs=runs(floor,t)
                rows.append(dict(subject=path.parent.parent.name,recording=path.parent.name,channel=channel,scope=scope,
                    primary=path.parent.parent.name in PRIMARY,n=int(keep.sum()),minimum=float(x[keep].min()),maximum=float(x[keep].max()),
                    adc_fullscale_hits=int(((x>=16383)&keep).sum()),adc_zero_hits=int(((x<=0)&keep).sum()),
                    upper_plateau_band_percent=float(100*ceiling.sum()/keep.sum()),
                    upper_plateau_longest_s=max((r[2] for r in top_runs),default=0.),
                    lower_floor_band_percent=float(100*floor.sum()/keep.sum()),
                    lower_floor_longest_s=max((r[2] for r in bottom_runs),default=0.)))
                if channel=='resp_belt' and scope=='word_only':
                    for a,b,duration in top_runs:
                        if duration>=.05:
                            episodes.append(dict(subject=path.parent.parent.name,recording=path.parent.name,
                                start_source_s=float(t[a]),end_source_s=float(t[b]),duration_s=duration,
                                round=df['round'].iloc[a],position=df.position.iloc[a],word=df.word.iloc[a],
                                minimum=float(x[a:b+1].min()),maximum=float(x[a:b+1].max())))
        if word.any():
            for (group,position,label),frame in df[df.phase=='word'].groupby(['round','position','word']):
                x=frame.resp_belt.to_numpy(float);times=frame.source_time_s.to_numpy(float)
                hit=(x>=UPPER[0])&(x<=UPPER[1]);r=runs(hit,times)
                word_rows.append(dict(subject=path.parent.parent.name,recording=path.parent.name,round=group,position=position,word=label,
                    belt_max=float(x.max()),upper_plateau_percent=float(100*hit.mean()),
                    longest_upper_plateau_s=max((v[2] for v in r),default=0.),
                    lower_floor_percent=float(100*((x>=LOWER[0])&(x<=LOWER[1])).mean())))
    summary=pd.DataFrame(rows);summary.to_csv(HERE/'raw_channel_audit.csv',index=False)
    pd.DataFrame(episodes).to_csv(HERE/'upper_plateau_episodes.csv',index=False)
    words=pd.DataFrame(word_rows);words.to_csv(HERE/'word_level_audit.csv',index=False)
    primary=summary[summary.primary&(summary.scope=='word_only')]
    print(primary[primary.channel=='resp_belt'][['subject','maximum','upper_plateau_band_percent','upper_plateau_longest_s','lower_floor_band_percent']].to_string(index=False))
    # Inspect a long P008 plateau with sufficient lead-in and recovery.
    p8=frames['P008__fin_'];t=p8.source_time_s.to_numpy();belt=p8.resp_belt.to_numpy()
    mask=(belt>=UPPER[0])&(belt<=UPPER[1])&p8.phase.eq('word').to_numpy()
    a,b,duration=max(runs(mask,t),key=lambda r:r[2]);start=t[a]-2;end=t[b]+2
    view=p8[(p8.source_time_s>=start)&(p8.source_time_s<=end)]
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(11,7))
    axes[0].plot(view.source_time_s-start,view.resp_belt,color='#238b62',lw=.9)
    axes[0].axhline(16383,color='#555',ls='--',lw=.8,label='Configured 14-bit full scale: 16383')
    axes[0].axhspan(*UPPER,color='#d65a37',alpha=.2,label='Observed plateau band: 13580-13632')
    axes[0].set_ylim(0,16800);axes[0].set_ylabel('Raw respiratory belt (ADC)');axes[0].legend(fontsize=9)
    axes[1].plot(view.source_time_s-start,view.resp_belt,color='#238b62',lw=.7)
    axes[1].axhspan(*UPPER,color='#d65a37',alpha=.2);axes[1].set_ylim(13540,13640)
    axes[1].set_ylabel('Zoom on the upper plateau (ADC)');axes[1].set_xlabel('Seconds from displayed segment start')
    for ax in axes:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'P008 belt: {duration:.2f} s near a common ceiling below ADC full scale')
    fig.tight_layout();fig.savefig(HERE/'figures/P008_upper_plateau.png',dpi=150);plt.close(fig)
    # Lower floor example with active breaths in the independent spirometer channel.
    p3=frames['P003'];meta=json.loads(next(DATA.glob('P003/*/session.json')).read_text())
    w=next(r for r in meta['ranges'] if r.get('phase')=='word' and r['round']==1)
    view=p3[(p3.source_time_s>=w['start_source_s'])&(p3.source_time_s<w['end_source_s'])]
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(11,6))
    axes[0].plot(view.source_time_s-w['start_source_s'],view.resp_belt,lw=.7,color='#238b62');axes[0].axhspan(*LOWER,color='#d65a37',alpha=.15)
    axes[0].set_ylabel('Raw belt (ADC)');axes[0].set_ylim(240,350)
    axes[1].plot(view.source_time_s-w['start_source_s'],view.spiro_raw,lw=.7,color='#2878b5');axes[1].set_ylabel('Raw spirometer (ADC)')
    axes[-1].set_xlabel('Seconds within the word window')
    for ax in axes:ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('P003: nearly fixed belt lower floor while spirometer shows breaths')
    fig.tight_layout();fig.savefig(HERE/'figures/P003_lower_floor.png',dpi=150);plt.close(fig)
    p8words=words[(words.subject=='P008__fin_')&(words.longest_upper_plateau_s>=.05)]
    report=f'''# Raw-signal saturation audit

The main seven recordings were checked across all three RAW channels, with calibration/setup distinguished from word trials. Other serial recordings in the uploaded folder were also scanned and are retained in the CSV audit.

## Main finding: P008 respiratory belt

The P008 final recording has strong evidence of upper saturation/flat-topping near 13,600 ADC counts. During word trials, 13.48% of belt samples are in the narrow 13,580-13,632 plateau band, with the longest continuous episode about {duration:.3f} seconds. {len(p8words)} of 24 word windows contain an episode of at least 50 ms in that band. Maximum raw belt value is 13,612. The earlier 23.24% figure referred to all values >=13,000, a broader threshold; it was not the fraction proven to be flat-topped.

Repeated peaks approach the same ceiling and remain almost constant there. Once a waveform is saturated, its true peak height, upper area and precise shape cannot be recovered uniquely by filtering or smoothing. Excessive gain is a plausible cause; a sensor/output-amplifier limit or other analog acquisition behavior could also produce this. The CSV cannot identify which component is responsible or what gain setting was used.

## This is not the uint16 integer ceiling

The recorded firmware identifier is BreathComm_R4_Buffered_v1.1. The available firmware sets ADC_BITS=14 and calls analogReadResolution(ADC_BITS). Its configured digital range is 0-16,383. Samples are stored in uint16_t (capacity up to 65,535) and printed as raw ADC readings; no 13,000/13,600 numeric clamp is present in the inspected firmware. None of the main seven raw channels reaches 16,383 or zero. The observed P008 plateau is therefore below the nominal ADC full scale, and does not support blaming an integer storage overflow. Confirm the analog source and ADC behavior on hardware to locate the limit.

## Other subjects and channels

The other six main subjects show no comparable upper-ceiling plateau in their belt recordings. No comparable upper or lower flat rail was found in EMG or raw spirometry in these seven recordings. This means no obvious saturation was detected, not that every subtle analog distortion is ruled out.

The respiratory belt repeatedly rests near 270 counts in several subjects. During word trials, the 250-290 band contains about 93.3% of P003 belt samples, 74.0% of P005, 70.5% of P006 final, 47.7% of P004 and 35.2% of P002. Some of this may be a legitimate resting/zero-tension level. P003 is particularly concerning because the spirometer still shows active breaths while the belt stays close to this floor. Lower analog saturation, offset/zero adjustment, belt tension/contact or a low-response sensor are possible; the recording alone cannot distinguish them. These lower-floor fractions must not be presented as confirmed clipped percentages.

## Live plotting and practical interpretation

The current fixed belt display range 0-13,200 is below the observed plateau at about 13,600. It can hide the top in the plot even though the raw values are still recorded. A fixed 0-16,383 display would expose the entire configured ADC range without auto-scaling. No plot or gain setting was changed by this audit.

For a hardware check, monitor raw belt values while changing gain/offset or belt tension and making progressively larger breaths. A peak that stays pinned to the same ceiling despite greater input supports saturation; if lowering gain restores a rounded peak, that identifies excessive gain as a contributor. The target is headroom at both the top and bottom, not merely keeping the displayed curve below 13,000.

## Files

- raw_channel_audit.csv: per recording/channel, overall and word-only min/max, nominal ADC rail hits, plateau/floor fractions and longest episodes.
- word_level_audit.csv: each word's belt peak and plateau/floor exposure.
- upper_plateau_episodes.csv: observed upper-plateau intervals >=50 ms with word/round identifiers.
- figures/P008_upper_plateau.png: raw flat top, full ADC scale and a magnified view.
- figures/P003_lower_floor.png: lower-floor belt signal alongside measured spirometer breaths.
- audit_saturation.py: reproducible read-only audit.

Thresholds: empirical upper band 13,580-13,632, belt lower-floor diagnostic band 250-290. Episode runs split on phase changes and timestamp gaps >10 ms. These thresholds are inspection aids, not hard-coded sensor specifications or signal corrections.
'''
    (HERE/'RESULTS.md').write_text(report,encoding='utf-8')
    (HERE/'settings.json').write_text(json.dumps(dict(primary_subjects=PRIMARY,upper_band=UPPER,lower_belt_band=LOWER,
        nominal_adc_bits=14,adc_fullscale=16383,read_only=True),indent=2))
    print('P008 affected word windows >=50ms:',len(p8words),flush=True)
    print('Other empirical-upper-rail recordings:',summary[(summary.channel=='resp_belt')&(summary.scope=='word_only')&(summary.upper_plateau_longest_s>=.05)][['subject','recording','upper_plateau_band_percent','upper_plateau_longest_s']].to_string(index=False),flush=True)


if __name__=='__main__':main()
