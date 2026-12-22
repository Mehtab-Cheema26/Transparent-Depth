"""Verify the corrected L515 metadata, source identities and paired statistics without a GPU.

Does not independently rescore the full depth arrays, which remain on the lab.
The original lab saved-array review and its checksums are preserved separately.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['JAX_ENABLE_X64'] = 'true'
import cv2
import numpy as np
import pandas as pd
import anchord_control as ac

REPO = Path(__file__).resolve().parents[1]
OUT = REPO/'results/transcg_metric_l515_v1'
SMOKE = REPO/'results/transcg_metric_smoke_v1'
FILES = {'ANALYSIS.md', 'deterministic.csv', 'empty_controls.json', 'identity.json', 'inputs.json',
         'paired.csv', 'review.json', 'rows.jsonl', 'runlog.jsonl', 'standalone_prior.csv', 'standalone_summary.json'}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return json.loads((OUT/name).read_text())


def canonical_digest(path):
    from historical_source import source_bytes
    raw = source_bytes(Path(path).relative_to(REPO).as_posix())
    return hashlib.sha256(raw.replace(b'\r\n', b'\n')).hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def close(first, second, message):
    require(np.isclose(first, second, rtol=1e-10, atol=1e-12), message)


def unit(row):
    return (int(row['scene']), int(row['idx']), int(row['cam']), int(row['seed']), row['condition'])


def bootstrap(diff, frames):
    """Independent calculation: average seed differences before whole-scene sampling."""
    diff = np.asarray(diff, float)
    if diff.ndim == 1:
        diff = diff[:, None]
    require(diff.shape[0] == len(frames) and np.isfinite(diff).all(), 'Invalid paired comparison matrix')
    means = diff.mean(axis=1)
    scenes = sorted({frame[0] for frame in frames})
    positions = [[i for i, f in enumerate(frames) if f[0] == scene] for scene in scenes]
    totals = np.asarray([means[index].sum() for index in positions])
    counts = np.asarray([len(index) for index in positions])
    draws = np.random.default_rng(0).integers(0, len(scenes), size=(10000, len(scenes)))
    replicates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(replicates, [.025, .975])
    return dict(mean_cm=float(means.mean()), low_cm=float(low), high_cm=float(high),
                scenes=13, frames=76, seed_means_cm=diff.mean(axis=0).tolist(),
                scenes_favoring_first=int(sum(means[index].mean() < 0 for index in positions)),
                frames_favoring_first=int((means < 0).sum()))


def review():
    identity, lab_review, inputs = read('identity.json'), read('review.json'), read('inputs.json')
    control = read('empty_controls.json')
    rows = [json.loads(line) for line in (OUT/'rows.jsonl').read_text().splitlines()]
    historical = json.loads((REPO/'results/anchord_pilot_v1/identity.json').read_text())
    original_inputs = json.loads((REPO/'results/anchord_pilot_v1/inputs.json').read_text())
    original_rows = [json.loads(line) for line in (REPO/'results/anchord_pilot_v1/rows.jsonl').read_text().splitlines()]
    old = {unit(row): row for row in original_rows}
    smoke_path = SMOKE
    smoke_report = json.loads((smoke_path/'report.json').read_text())
    manifest = json.loads((REPO/'manifest.json').read_text())
    frames = sorted((r['scene'], r['idx'], r['cam']) for r in manifest if r['cam'] == 2)
    require(len(frames) == 76 and len(set(frames)) == 76 and len({f[0] for f in frames}) == 13, 'Wrong pilot selection')
    require(digest(REPO/'manifest.json') == '8687675134654ca5c203c0d8efea350b0d9e343acce75e0567fde66fbb162bcd', 'Manifest changed')
    conditions = ('F', 'G:gdino_sam2_glass_dilate3', 'G:gdino_sam2_glass', 'G:oracle')
    seeds = range(5)
    expected = {(*f, s, c) for f in frames for s in seeds for c in conditions}
    by_unit = {unit(row): row for row in rows}
    require(len(rows) == 1520 and len(by_unit) == 1520 and set(by_unit) == expected, 'Missing/duplicate/foreign pilot calls')
    require(identity['kind'] == 'unit_corrected_transcg_l515_pilot_v1' and identity['n_frames'] == 76 and
            identity['seeds'] == list(seeds) and set(identity['conditions']) == set(conditions) and
            identity['loader'] == 'transcg_metric.load_frame' and identity['output_units'] == 'metres' and
            identity['depth_units_per_metre'] == {'1':1000., '2':4000.} and identity['scale'] == 1. and
            identity['uncontrolled'] is False, 'Wrong corrected run settings')
    frame_dicts = [dict(scene=s, idx=i, cam=c) for s, i, c in frames]
    require(identity['frames_sha256'] == json_digest(frame_dicts), 'Frozen frame digest differs')
    require(identity['inputs_sha256'] == json_digest(inputs), 'Input inventory checksum differs')
    require(lab_review['passed'] is True and lab_review['calls'] == 1520 and lab_review['frames'] == 76 and
            lab_review['scenes'] == 13 and lab_review['pixel_rescored_maps'] == 1520 and lab_review['empty_pairs'] == 100,
            'Lab review is incomplete')
    require(lab_review['identity_sha256'] == digest(OUT/'identity.json') and
            lab_review['ledger_sha256'] == digest(OUT/'rows.jsonl'), 'Lab review is bound to other evidence')
    for name, checksum in lab_review['output_sha256'].items():
        require(name in FILES and digest(OUT/name) == checksum, f'Changed analysis artifact: {name}')
    for scope in (identity['code_sha256'], lab_review['source_sha256']):
        for name, checksum in scope.items():
            require(Path(name).name == name and canonical_digest(REPO/'code'/name) == checksum,
                    f'Canonical source differs from the prepared source: {name}')
    require(canonical_digest(REPO/'controls/transcg_metric_pilot_v1/PROTOCOL.md') == identity['protocol_sha256'], 'Protocol changed')
    package = json.loads((OUT/'source_bundle/transfer_manifest.json').read_text())
    for name in ('41_run_transcg_metric_pilot.py','42_analyze_transcg_metric_pilot.py','metric_pilot_support.py'):
        require(identity['code_sha256'][name] == package['files']['code/'+name], 'Runner was not the privately transferred source')
    for name in ('anchord', 'solver', 'key_rule'):
        require(identity[name] == historical[name] and identity[name] == smoke_report['identity'][name], f'Changed {name}')
    for name in ('device', 'versions', 'depth_units_per_metre', 'calibration_sha256'):
        require(identity[name] == smoke_report['identity'][name], f'Runtime differs from passing smoke: {name}')
    require(identity['smoke_gate']['identity'] == smoke_report['identity'] and
            identity['smoke_gate']['report_sha256'] == digest(smoke_path/'report.json'), 'Different smoke gate')
    for name, checksum in identity['smoke_gate']['evidence_sha256'].items():
        require(digest(smoke_path/name) == checksum, 'Smoke evidence hash differs')
    for cam, checksum in identity['calibration_sha256'].items():
        name = {'1':'1-camIntrinsics-D435.npy','2':'2-camIntrinsics-L515.npy'}[cam]
        require(digest(REPO/'calibration/transcg'/name) == checksum, 'Released calibration differs')
    expected_frame_keys = {f'{s}_{i}_{c}' for s,i,c in frames}
    require(set(inputs) == expected_frame_keys, 'Input frame inventory is incomplete')
    masks, original_n, bundle_hashes = {}, {}, {}
    for f in frames:
        key = '_'.join(map(str, f))
        for name, checksum in original_inputs[key].items():
            require(inputs[key][name] == checksum, f'Frozen original input differs: {key}/{name}')
        original_n[f] = old[(*f,0,'F')]['n']
        for name in ('gdino_sam2_glass_dilate3', 'gdino_sam2_glass'):
            path = REPO/'masks'/name/(key+'.png')
            require(digest(path) == inputs[key]['mask:'+name], 'Frozen mask payload changed')
            mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            require(mask is not None and mask.shape == (720,1280) and np.isin(mask,[0,255]).all(), 'Invalid original mask')
            masks[f,name] = int(np.count_nonzero(mask))
    for row in rows:
        f, seed, condition = unit(row)[:3], row['seed'], row['condition']
        require(row['output_units'] == 'metres' and row['cov'] == 1 and row['n'] == original_n[f], 'Wrong units or scored support')
        values = [row[name] for name in ('mae','rmse','rel','d105','d110','d125','init_s','init_b','seconds')]
        require(np.isfinite(values).all() and row['mae'] >= 0 and row['rmse']+1e-12 >= row['mae'] and row['rel'] >= 0 and
                0 <= row['d105'] <= row['d110'] <= row['d125'] <= 1 and row['seconds'] > 0, 'Invalid metric/init/runtime')
        expected_key = ac.key_words(ac.frame_key(seed, *f))
        require(row['key'] == expected_key, 'Key is not the declared frame/seed key')
        require(row['sensor_shape'] == [720,1280] and row['mde_shape'] == [720,1280] and
                row['sensor_dtype'] == 'float32' and row['mde_dtype'] == 'float32', 'Wrong actual input arrays')
        method, mask_name = ac.parse_condition(condition)
        require(row['method'] == method and row['mask_name'] == mask_name, 'Condition label mismatch')
        pixels = 0 if mask_name is None else old[(*f,0,'G:oracle')]['mask_pixels'] if mask_name == 'oracle' else masks[f,mask_name]
        require(row['mask_pixels'] == pixels, 'Mask area differs from frozen mask')
        if condition != 'F':
            frow = by_unit[(*f,seed,'F')]
            require(row['valid_sensor_pixels'] <= frow['valid_sensor_pixels'], 'Mask added retained sensor pixels')
            for field in ('mde_shape','mde_dtype','mde_sha256','mde_nan_sha256'):
                require(row[field] == frow[field], 'Prior changed between methods')
        key = '_'.join(map(str, f))
        require(row['input_bundle'] == f'frames/{key}.npz' and
                row['depth_file'] == f"depth/{key}_seed{seed}_{condition.replace(':','-')}.npz", 'Unexpected array path')
        if f in bundle_hashes:
            require(bundle_hashes[f] == row['input_bundle_sha256'], 'Frame bundle changed between methods/seeds')
        bundle_hashes[f] = row['input_bundle_sha256']
        require(len(row['depth_file_sha256']) == 64 and len(row['input_bundle_sha256']) == 64, 'Missing saved array fingerprint')
    expected_empty = {(*f,s,'G:'+name) for f in frames for s in seeds
                      for name in ('gdino_sam2_glass_dilate3','gdino_sam2_glass') if masks[f,name] == 0}
    require(len(expected_empty) == 100 and control['passed'] is True and control['pairs'] == 100 and
            control['tolerances'] == dict(pixel_m=.001,mae_m=.0001,init=.000001), 'Wrong empty control set/tolerances')
    require({tuple(c['unit']) for c in control['comparisons']} == expected_empty and len(control['comparisons']) == 100,
            'Missing or duplicate empty control comparisons')
    for item in control['comparisons']:
        u = tuple(item['unit'])
        a, b = by_unit[u[:-1]+('F',)], by_unit[u]
        require(not ac.input_differences(a,b) and not item['input_fields_differ'], 'Empty mask changed actual input')
        require(item['same_shape'] and item['same_finite'] and item['passed'] is True and
                0 <= item['max_abs_m'] <= .001 and 0 <= item['mae_diff_m'] <= .0001 and 0 <= item['init_diff'] <= .000001,
                'Empty-mask control outside declared bounds')
        close(item['mae_diff_m'], abs(a['mae']-b['mae']), 'Recorded empty MAE difference wrong')
        close(item['init_diff'], max(abs(a['init_s']-b['init_s']),abs(a['init_b']-b['init_b'])), 'Recorded empty initialization difference wrong')

    df = pd.DataFrame(rows)
    direct = pd.read_csv(OUT/'deterministic.csv')
    expected_direct = {(*f,name,method) for f in frames for name in ('gdino_sam2_glass_dilate3','gdino_sam2_glass','oracle')
                       for method in ('A','B','C','C2','D','E0','E')}
    direct_ids = [tuple(r[k] for k in ('scene','idx','cam','mask_name','method')) for r in direct.to_dict('records')]
    require(len(direct_ids) == 1596 and set(direct_ids) == expected_direct, 'Deterministic results are incomplete')
    require(np.isfinite(direct[['mae','rmse','rel','cov']].to_numpy()).all(), 'Undefined deterministic accuracy')
    for row in direct.to_dict('records'):
        f = tuple(row[k] for k in ('scene','idx','cam'))
        require(row['reference_pixels'] == original_n[f] and 0 < row['n'] <= original_n[f], 'Invalid deterministic support')
        close(row['cov'],row['n']/row['reference_pixels'],'Wrong deterministic coverage')
    D = {(r['scene'],r['idx'],r['cam'],r['mask_name']):r for r in direct[direct.method=='D'].to_dict('records')}
    wide = {c:np.asarray([[by_unit[(*f,s,c)]['mae']*100 for s in seeds] for f in frames]) for c in conditions}
    differences = {c+' - F':wide[c]-wide['F'] for c in conditions if c != 'F'}
    differences['G:gdino_sam2_glass - G:gdino_sam2_glass_dilate3'] = wide[conditions[2]]-wide[conditions[1]]
    differences['G:gdino_sam2_glass_dilate3 - G:oracle'] = wide[conditions[1]]-wide[conditions[3]]
    for name in ('gdino_sam2_glass_dilate3','gdino_sam2_glass','oracle'):
        d = np.asarray([D[(*f,name)]['mae']*100 for f in frames])[:,None]
        for c in ('F','G:'+name): differences[f'D[{name}] - {c}'] = d-wide[c]
    paired = pd.read_csv(OUT/'paired.csv')
    require(len(paired) == 4180 and set(paired.camera) == {'L515'} and set(paired.comparison) == set(differences), 'Wrong paired comparison set')
    observed = {}
    for r in paired.to_dict('records'):
        key = (r['scene'],r['idx'],r['cam'],r['seed'],r['comparison'])
        require(key not in observed, 'Duplicate paired comparison row')
        observed[key] = r['diff_cm']
    for name,diff in differences.items():
        for i,f in enumerate(frames):
            for s in seeds: close(observed[(*f,s,name)],diff[i,s],'Paired difference differs from ledger')
    summaries = {name:bootstrap(diff,frames) for name,diff in differences.items()}
    means = {c:dict(mae_cm=float(v.mean()),seed_means_cm=v.mean(axis=0).tolist()) for c,v in wide.items()}
    global_comparisons = {}
    for name in ('gdino_sam2_glass_dilate3','gdino_sam2_glass','oracle'):
        for a,b in (('C2','C'),('D','C2'),('D','C')):
            x = direct[(direct.mask_name==name)&(direct.method==a)].set_index(['scene','idx','cam']).loc[frames]
            y = direct[(direct.mask_name==name)&(direct.method==b)].set_index(['scene','idx','cam']).loc[frames]
            require((x.scored_support_sha256 == y.scored_support_sha256).all(), 'Global comparison has differing scored pixels')
            global_comparisons[name+': '+a+' - '+b] = bootstrap((x.mae.to_numpy()-y.mae.to_numpy())*100,frames)
    # Regenerate the original Markdown and CSV calculations from the frozen sources too.
    spec = importlib.util.spec_from_file_location('frozen_pilot_analyzer',REPO/'code/42_analyze_transcg_metric_pilot.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    analyzer = mod.load_analysis()
    body, regenerated_pairs = analyzer.analyze(df,identity,{name:direct[direct.mask_name==name] for name in mod.MASK_NAMES})
    supplied = (OUT/'ANALYSIS.md').read_text()
    regenerated_body = body+mod.global_tables(direct,analyzer)
    require(supplied.endswith(regenerated_body),'Markdown numerical tables do not reproduce')
    for name,result in summaries.items():
        source_diff = regenerated_pairs[regenerated_pairs.comparison==name].pivot(index=analyzer.FRAME,columns='seed',values='diff_cm').loc[frames]
        source_summary = analyzer.summarize(source_diff)
        for a,b in (('mean_cm','mean'),('low_cm','low'),('high_cm','high')):
            close(result[a],source_summary[b],'Independent bootstrap differs')
    prior = pd.read_csv(OUT/'standalone_prior.csv')
    require(len(prior)==76 and set(map(tuple,prior[['scene','idx','cam']].to_numpy()))==set(frames),'Wrong standalone prior frames')
    prior = prior.set_index(['scene','idx','cam']).loc[frames]
    standalone = read('standalone_summary.json')
    for name in ('sensor_all_mae','sensor_oracle_excluded_mae','sensor_all_cov','sensor_oracle_excluded_cov',
                 'reference_affine_mae_m','reference_constant_mae_m','spearman'):
        require(np.isfinite(prior[name]).all() and standalone['defined_frame_counts'][name]==76,'Undefined prior scores')
        close(float(prior[name].mean()),standalone[name],'Standalone summary does not reproduce')
    for f in frames:
        n = prior.loc[f]
        close(n['sensor_oracle_excluded_mae'],D[(*f,'oracle')]['mae'],'Oracle D differs from unfused oracle-aligned prior on glass')
        c2 = direct[(direct.mask_name=='oracle')&(direct.method=='C2')].set_index(['scene','idx','cam']).loc[f]
        close(n['sensor_all_mae'],c2.mae,'Oracle output exclusion differs from sensor-all standalone prior')
    times = df.seconds.to_numpy(float)
    result = dict(status='PASS',archive_sha256=read('local_review.json')['archive_sha256'],calls=1520,frames=76,scenes=13,seeds=list(seeds),
                  conditions=list(conditions),recorded_units='metres, released L515 PNGs divided by 4000',
                  local_checks=dict(frozen_inputs_and_source_identity='PASS',exact_call_and_deterministic_coverage='PASS',
                                    declared_keys=380,paired_rows_recomputed=4180,independent_scene_bootstrap='PASS',
                                    regenerated_markdown_tables='PASS',standalone_summary='PASS'),
                  lab_array_review=dict(pixel_rescored_maps_reported=1520,empty_pairs_reported=100,
                                        max_empty_pixel_difference_m_reported=max(c['max_abs_m'] for c in control['comparisons'])),
                  local_full_prediction_arrays_rescored=0,
                  review_limit='Metadata/source/arithmetic/statistics reviewed locally. Full output arrays remain on lab; pixel checks are the recorded lab review.',
                  mean_errors=means,paired_comparisons=summaries,global_comparisons=global_comparisons,standalone_summary=standalone,
                  solver_seconds_sum=float(times.sum()),solver_seconds_mean=float(times.mean()),publication='Published metadata verification; no inference or publication performed by this verifier')
    print(json.dumps({k:result[k] for k in ('status','calls','frames','scenes','local_checks','lab_array_review','mean_errors','solver_seconds_sum')},indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Optional new local verification receipt')
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise SystemExit('Preserve the existing receipt and choose a new --out')
    result = review()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
