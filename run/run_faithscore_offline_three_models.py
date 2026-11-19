"""Frozen FaithScore datasets and two replay epochs, with a memory-budgeted queue.

The three pilots run serially. Formal collection, replay, and evaluation may
overlap within GPU reservations. Each model evaluates after its own training.
Each phase has its own lock and durable result, so a restarted queue adopts live
children instead of launching duplicate training.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

CONTROL = Path('/root/autodl-tmp/output/mvpg_routedkl_experiments')
DATA = Path('/root/autodl-tmp/data/coco_faithscore_train5000_20261104/images.jsonl')
DATA_SHA = '1a0b8a4bb4022daf11828d90a405ffda75a1df1f2f7976cfc6c9c927ce25b50f'
PYTHON = '/root/miniconda3/envs/mvpg/bin/python'
QWEN_PYTHON = '/root/autodl-tmp/envs/mvpg-qwen-release/bin/python'
PHASES = ('pilot_corpus', 'pilot_train', 'corpus', 'dataset', 'train', 'report', 'evaluate')
PILOT_IMAGES = 24
EVALUATION_POLICY = 'per_model_training_complete_memory_budgeted_evaluation'
AMENDMENT_SCHEMA = 'mvpg_faithscore_parallel_evaluation_amendment_v1'
LEGACY_EVALUATION_POLICY = 'all_training_completed_then_serial_evaluation'
MODELS = {
    'llava7b': {'control': 'per_sample_purekl_coco7b_2epoch_20261111',
        'python': PYTHON, 'family': 'llava15', 'label': 'LLaVA-7B', 'schema_model': 'llava7b',
        'initial_sha': '5000088e235c361fa871975f2adfcae8b7fe1cf20f05ed07dc070ae3ded8e464',
        'collection_gib': 48, 'training_gib': 20, 'evaluation_gib': 24},
    'llava13b': {'control': 'per_sample_purekl_coco13b_2epoch_20261110',
        'python': PYTHON, 'family': 'llava15', 'label': 'LLaVA-13B', 'schema_model': '13b',
        'initial_sha': '7c8e00afdb0807cd5c2a6f3798bd24d8aabcbd8c5574830498c4833a0fcc390d',
        'collection_gib': 62, 'training_gib': 34, 'evaluation_gib': 36},
    'qwen25vl7b': {'control': 'per_sample_purekl_coco_qwen25vl7b_2epoch_20261111',
        'python': QWEN_PYTHON, 'family': 'qwen25_vl', 'label': 'Qwen2.5-VL-7B', 'schema_model': 'qwen25vl7b',
        'initial_sha': '69dec06557c493a40ccdc2bbdc0a33833e069c94a5bc7d8ac3b73995882a19b7',
        'collection_gib': 50, 'training_gib': 24, 'evaluation_gib': 28},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return Path(path).read_text(encoding='utf-8')


def json_read(path):
    return json.loads(read(path))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    path = Path('/proc') / str(pid)
    try:
        return path.is_dir() and (path / 'stat').read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def drop_options(arguments, names):
    result, i = [], 0
    while i < len(arguments):
        if arguments[i] in names:
            require(i + 1 < len(arguments) and not arguments[i + 1].startswith('--'),
                    'Expected a value for removed option ' + arguments[i])
            i += 2
        else:
            result.append(arguments[i])
            i += 1
    return result


def control_arguments(control, plan):
    protocol = json_read(control / 'experiment_protocol.json')
    if 'command' in protocol:
        command = protocol['command']
        index = next(i for i, item in enumerate(command) if item.endswith('train_faithscore_online.py'))
        arguments = command[index + 1:]
    elif 'common_arguments' in protocol:
        arguments = protocol['common_arguments']
    else:
        raise RuntimeError('Control does not contain a reproducible training command')
    arguments = drop_options(arguments, {'--input', '--expected-images', '--output-dir', '--init-checkpoint',
        '--max-attempts', '--max-updates', '--continue-from'})
    # Historical defaults are written explicitly in this experiment's sealed CLI.
    for key, value in (('--lora-rank', plan['config']['lora_rank']),
                       ('--lora-alpha', plan['config']['lora_alpha'])):
        if key not in arguments:
            arguments += [key, str(value)]
    require('--spancalib-model-root' not in arguments and '--share-verifier-backbone' not in arguments,
            'Expected the original independent FaithScore feedback')
    return arguments


def adapt_evaluator(original, key):
    """Change training identity and labels only; benchmark commands stay byte-identical."""
    profile = MODELS[key]
    needle = '        data = Path(plan["config"]["input"])'
    guard = '''        require(plan["config"].get("data_source") == "offline_frozen_base"
                and plan["config"].get("verifier_execution") == "offline_frozen_faithscore_replay_v1"
                and plan["config"]["offline_feedback"]["fresh_rollouts_during_student_training"] == 0
                and plan["config"]["offline_feedback"]["feedback_recomputed_during_student_training"] is False,
                "Expected immutable FaithScore replay, without student rollouts or new feedback")
'''
    replacements = [(needle, guard + needle),
        (profile['label'] + ' 逐样本纯 KL 两轮独立评估表', profile['label'] + ' FaithScore 离线数据两轮评估表'),
        ('mvpg_per_sample_purekl_' + profile['schema_model'] + '_epoch_evaluation_v1',
         'mvpg_faithscore_offline_' + key + '_epoch_evaluation_v1'),
        ('("图片推理数", "image_attempts")', '("固定样本呈现数", "image_attempts")')]
    if key == 'llava7b':
        replacements += [('and plan["config"].get("verifier_execution") is None',
                           'and plan["config"].get("verifier_execution") == "offline_frozen_faithscore_replay_v1"')]
    for before, after in replacements:
        require(original.count(before) == 1, 'Control evaluator changed: ' + before[:80])
        original = original.replace(before, after)
    return original


def environment(source):
    env = dict(os.environ)
    env.update(PYTHONPATH=str(source), OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
        TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    return env


def phase_command(root, key, phase):
    directory, profile = root / key, MODELS[key]
    protocol = json_read(directory / 'experiment_protocol.json')
    arguments = list(protocol['common_arguments'])
    pilot = phase.startswith('pilot_')
    count = PILOT_IMAGES if pilot else 5000
    source_input = directory / 'pilot_images.jsonl' if pilot else DATA
    corpus = directory / ('pilot_corpus' if pilot else 'corpus')
    python = profile['python']
    if phase in {'pilot_corpus', 'corpus'}:
        return [python, '-u', 'run/prepare_faithscore_offline.py', *arguments,
            '--input', str(source_input), '--expected-images', str(count), '--output-dir', str(corpus)]
    if phase in {'pilot_train', 'train'}:
        arguments = drop_options(arguments, {'--verifier-python'})
        return [python, '-u', 'run/train_faithscore_offline.py', *arguments,
            '--input', str(source_input), '--expected-images', str(count), '--corpus', str(corpus),
            '--output-dir', str(directory / phase), '--init-checkpoint', protocol['initial_checkpoint']['path'],
            '--max-attempts', str(count * 2)]
    if phase == 'dataset':
        return [python, '-u', 'run/export_faithscore_offline_dataset.py',
            '--corpus', str(corpus), '--output-dir', str(directory / 'dataset')]
    if phase == 'report':
        return [python, '-u', 'run/summarize_spancalib_training.py',
            '--train-dir', str(directory / 'train'), '--output-dir', str(directory / 'training_reports')]
    if phase == 'evaluate':
        return [python, '-u', str(Path(__file__).with_name('evaluate_faithscore_parallel.py').resolve()),
            '--training-root', str(directory), '--source', str(directory / 'source'),
            '--queue-root', str(root), '--model-key', key]
    raise ValueError('Unknown phase')


def validate_initialization(directory, initial):
    import torch
    from mvpg_run.claim_feedback.online_training import _initial_checkpoint
    before = _initial_checkpoint(Path(initial))
    plan = json_read(directory / 'plan.json')
    require(plan['settings']['initial_checkpoint'] == before and not plan.get('continuation'),
            'Student initialization differs from the zero-update control')
    after_path = directory / 'checkpoint-000000'
    _initial_checkpoint(after_path)
    def weights(path):
        binary = path / 'adapter_model.bin'
        if binary.exists():
            return torch.load(binary, map_location='cpu', weights_only=True)
        from safetensors.torch import load_file
        return load_file(str(path / 'adapter_model.safetensors'), device='cpu')
    a, b = weights(Path(initial)), weights(after_path)
    require(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a),
            'Initial student tensor values changed')
    dump(directory.with_name(directory.name + '.initialization.json'),
         {'zero_update_initialization': True, 'exact_equal_tensors': len(a),
          'initial_state_sha256': before['state_sha256']})


def validate_training(root, key, phase):
    directory = root / key
    training = directory / phase
    pilot = phase == 'pilot_train'
    count = PILOT_IMAGES if pilot else 5000
    manifest, plan = json_read(training / 'manifest.json'), json_read(training / 'plan.json')
    protocol = json_read(directory / 'experiment_protocol.json')
    control = json_read(Path(protocol['control_root']) / 'train/plan.json')
    ignored = {'image_root', 'target_attempts'}
    require({k:v for k,v in plan['settings'].items() if k not in ignored}
            == {k:v for k,v in control['settings'].items() if k not in ignored},
            'Offline optimization/generation settings differ from the matched control')
    require(manifest['status'] == 'completed' and manifest['counts']['attempted'] == count * 2,
            'Training did not complete the fixed presentation budget')
    config = plan['config']
    require(config['model_name'] == control['config']['model_name']
            and config['student_family'] == MODELS[key]['family']
            and config['data_source'] == 'offline_frozen_base'
            and config['verifier_execution'] == 'offline_frozen_faithscore_replay_v1'
            and config['offline_feedback']['fresh_rollouts_during_student_training'] == 0
            and config['offline_feedback']['feedback_recomputed_during_student_training'] is False,
            'Unexpected model or non-frozen training feedback')
    if key == 'qwen25vl7b':
        require(config['qwen_processor'] == control['config']['qwen_processor'], 'Qwen processor differs')
    from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
    source_input = directory / 'pilot_images.jsonl' if pilot else DATA
    frozen = FrozenCorpus(directory / ('pilot_corpus' if pilot else 'corpus'), source_input, expected_images=count)
    frozen.assert_integrity()
    require(frozen.provenance == config['offline_feedback'], 'Training used a different sealed corpus')
    validate_initialization(training, protocol['initial_checkpoint']['path'])
    if not pilot:
        return
    rows = [json.loads(line) for line in read(training / 'steps.jsonl').splitlines() if line.strip()]
    accepted = [row for row in rows if not row['skipped']]
    require(len(rows) == count * 2 and accepted, 'Pilot has no valid optimization steps')
    require(manifest['counts']['optimizer_steps'] == len(accepted)
            and [row['routed_optimizer_step'] for row in accepted] == list(range(1, len(accepted)+1)),
            'Pilot must perform one independent AdamW update per valid answer')
    correction, retention = [], []
    for row in accepted:
        require(all(row.get(k) is None or math.isfinite(row[k])
                    for k in ('positive_loss', 'negative_loss', 'actual_update_norm')), 'Non-finite pilot loss/update')
        if row['update_branch'] == 'correction':
            correction.append(row)
            require(row['positive_objective'] == 'nll' and row['actual_correction_sign_ok'] is True
                    and (row.get('actual_positive_dot') is None or row['actual_positive_dot'] <= 0),
                    'Pilot correction violates its sample-local gradient guard')
        elif row['update_branch'] == 'retention':
            retention.append(row)
            require(row['positive_objective'] == 'reference_kl' and row['negative_loss'] is None
                    and row['positive_guard_satisfied'] is True and row['actual_positive_dot'] <= 0
                    and row['actual_update_norm'] <= .001000001 and not row.get('projection_applied')
                    and 'kl_nll_dot_before' not in row
                    and math.isclose(row['positive_loss'], .1*row['positive_reference_kl'], rel_tol=1e-5, abs_tol=1e-10),
                    'Pilot retention must be independent pure reference KL')
        else:
            raise RuntimeError('Unexpected accepted pilot branch')
    dump(directory / 'pilot_summary.json', {'passed': True, 'fixed_images': count, 'presentations': count*2,
        'counts': manifest['counts'], 'routing_counts': manifest['routing_counts'],
        'correction_steps': len(correction), 'pure_kl_steps': len(retention),
        'branches_not_observed': [name for name, values in [('correction',correction),('retention',retention)] if not values],
        'branch_coverage_policy': 'validate every observed branch; absence is reported, never relabel examples',
        'formal_uses_pilot_updated_adapter': False})


def validate_phase(root, key, phase):
    directory = root / key
    if phase in {'pilot_corpus', 'corpus'}:
        from mvpg_run.claim_feedback.offline_feedback import FrozenCorpus
        pilot = phase == 'pilot_corpus'
        count = PILOT_IMAGES if pilot else 5000
        frozen = FrozenCorpus(directory / phase, directory / 'pilot_images.jsonl' if pilot else DATA, expected_images=count)
        frozen.assert_integrity()
        manifest = frozen.manifest
        control = json_read(CONTROL / MODELS[key]['control'] / 'train/plan.json')
        require(manifest['status'] == 'completed' and manifest['schema'] == 'mvpg_frozen_faithscore_corpus_v1'
                and manifest['feedback_protocol'] == control['feedback'], 'Frozen feedback differs from the FaithScore control')
    elif phase in {'pilot_train', 'train'}:
        validate_training(root, key, phase)
    elif phase == 'dataset':
        manifest = json_read(directory / 'dataset/manifest.json')
        require(manifest['status'] == 'completed' and manifest['image_count'] == 5000,
                'Dataset export must preserve all 5000 answers without copying images')
    elif phase == 'report':
        require((directory / 'training_reports/summary.json').is_file(), 'Training window report missing')
    elif phase == 'evaluate':
        result = json_read(directory / 'epoch_evaluation/epoch_results.json')
        require(result['status'] == 'completed'
                and [row['image_attempts'] for row in result['epochs']] == [5000,10000]
                and all(row['status'] == 'completed' and row['stages_completed'] == 11 for row in result['epochs']),
                'Expected two exact epoch checkpoints with all 11 benchmark stages')


def run_phase(root, key, phase):
    import fcntl
    directory = root / key
    source = directory / 'source'
    sys.path.insert(0, str(source))
    with (directory / 'phase.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result_path = directory / 'phase_results' / (phase + '.json')
        if result_path.is_file():
            require(json_read(result_path)['status'] == 'completed', 'An earlier phase failed; inspect before resuming')
            validate_phase(root, key, phase)
            return
        status = {'stage': 'evaluation' if phase == 'evaluate' else phase, 'phase': phase,
            'pid': os.getpid(), 'model_key': key, 'updated_utc': now(), 'epochs': 2,
            'fresh_rollout_images': 5000, 'target_fixed_example_presentations': 10000}
        dump(directory / 'job_status.json', status)
        started = now()
        try:
            command = phase_command(root, key, phase)
            child = subprocess.Popen(command, cwd=source, env=environment(source), stdin=subprocess.DEVNULL)
            dump(directory / 'job_status.json', dict(status, child_pid=child.pid))
            code = child.wait()
            require(code == 0, phase + ' exited with code ' + str(code) + '; inspect phase log')
            validate_phase(root, key, phase)
            dump(result_path, {'status': 'completed', 'phase': phase, 'started_utc': started, 'completed_utc': now()})
            stage = 'completed' if phase == 'evaluate' else ('training_completed' if phase == 'report' else phase + '_completed')
            dump(directory / 'job_status.json', dict(status, stage=stage, updated_utc=now()))
        except BaseException as exc:
            # Network exceptions belong to the redacted child log, never this metadata.
            dump(result_path, {'status': 'failed', 'phase': phase, 'started_utc': started,
                'completed_utc': now(), 'error_type': type(exc).__name__,
                'error': str(exc) if isinstance(exc, RuntimeError) else 'Inspect phase log'})
            dump(directory / 'job_status.json', dict(status, stage='failed', failed_phase=phase, updated_utc=now()))
            raise


def gpu_memory():
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=memory.total,memory.free,memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    total, free, used = [int(x.strip()) for x in raw.splitlines()[0].split(',')]
    return {'total_mib':total,'free_mib':free,'used_mib':used}


def reservation(key, phase, state):
    if phase in {'dataset','report'}:
        return 0
    kind = ('collection' if phase in {'pilot_corpus','corpus'}
            else 'evaluation' if phase == 'evaluate' else 'training')
    base = MODELS[key][kind + '_gib'] * 1024
    # Training pilot peaks are a conservative additional floor for inference;
    # evaluator-specific floors also cover longer benchmark answers.
    measured_kind = 'training' if kind == 'evaluation' else kind
    measured = state.get('pilot_peak_mib',{}).get(key,{}).get(measured_kind)
    return max(base, math.ceil(measured + 6*1024)) if measured else base


def admissible(required, active_reserved, gpu, *, margin_mib=8*1024):
    return required == 0 or (active_reserved + required <= gpu['total_mib'] - margin_mib
                            and gpu['free_mib'] >= required + margin_mib)


def phase_ready(key, phase, active, *, all_pilots):
    """Apply pilot serialization and per-model exclusion, without a global eval gate.

    ``phase`` must come from pending_phase, which enforces each model's durable
    collection -> training -> report -> evaluation prerequisites.
    """
    if phase is None or key in active:
        return False
    return all_pilots or (not active and phase in {'pilot_corpus', 'pilot_train'})


def scheduling_amendment(root):
    """Validate an explicit scheduling-only migration of an existing sealed run."""
    path = root / 'scheduling_amendment.json'
    if not path.is_file():
        return None
    amendment = json_read(path)
    require(amendment.get('schema') == AMENDMENT_SCHEMA
            and amendment.get('policy') == EVALUATION_POLICY,
            'Unsupported scheduling amendment')
    require(amendment.get('updated_supervisor_sha256') == sha(Path(__file__)),
            'Scheduling amendment does not match the running supervisor')
    wrapper = Path(__file__).with_name('evaluate_faithscore_parallel.py')
    require(wrapper.is_file() and amendment.get('wrapper_sha256') == sha(wrapper),
            'Scheduling amendment does not match the evaluation wrapper')
    for key in MODELS:
        protocol = json_read(root / key / 'experiment_protocol.json')
        require(protocol.get('supervisor_sha256') == amendment.get('original_supervisor_sha256')
                and protocol.get('evaluation_schedule') == LEGACY_EVALUATION_POLICY,
                'Scheduling amendment does not match the original sealed protocol: ' + key)
    return amendment


def seal_matches(protocol, sealed, amendment=None):
    """Compare every sealed value; only an approved supervisor hash may differ."""
    expected = dict(protocol)
    if amendment is not None:
        expected['supervisor_sha256'] = amendment['original_supervisor_sha256']
    return sealed == expected


def evaluation_wrapper_metadata(amendment=None):
    # Existing seals remain byte-for-byte historical; their amendment binds the
    # wrapper. Fresh seals must bind it directly for subsequent safe resumes.
    if amendment is not None:
        return {}
    wrapper = Path(__file__).with_name('evaluate_faithscore_parallel.py')
    require(wrapper.is_file(), 'Parallel evaluation wrapper is missing')
    return {'evaluation_wrapper_sha256': sha(wrapper)}


def seal(root):
    require(sha(DATA) == DATA_SHA, 'COCO5000 manifest differs from the matched controls')
    amendment = scheduling_amendment(root)
    for key, profile in MODELS.items():
        directory, control = root / key, CONTROL / profile['control']
        directory.mkdir(exist_ok=True)
        (directory / 'phase_results').mkdir(exist_ok=True)
        source = directory / 'source'
        require(source.is_dir(), 'Each model needs its own copied source snapshot')
        plan = json_read(control / 'train/plan.json')
        initial = plan['settings']['initial_checkpoint']
        require(initial['state_sha256'] == profile['initial_sha']
                and sha(Path(initial['path']) / 'online_state.json') == profile['initial_sha'], 'Zero adapter state changed')
        for name, checksum in initial['files_sha256'].items():
            require(sha(Path(initial['path']) / name) == checksum, 'Zero adapter file changed: '+name)
        require(plan['config'].get('student_family','llava15') == profile['family'], 'Wrong control model family')
        arguments = control_arguments(control, plan)
        evaluator = adapt_evaluator(read(control / 'evaluate_epochs.py'), key)
        eval_path = directory / 'evaluate_epochs.py'
        if eval_path.exists():
            require(read(eval_path) == evaluator, 'Sealed evaluator changed')
        else:
            eval_path.write_text(evaluator, encoding='utf-8')
        preserved = {}
        for name in ('online_training.py','optimization.py','backends.py','qwen_backend.py','faithscore_feedback.py'):
            old = control / 'source/mvpg_run/claim_feedback' / name
            new = source / 'mvpg_run/claim_feedback' / name
            if old.is_file():
                require(sha(old) == sha(new), 'Matched control training or feedback implementation differs: '+name)
                preserved[name] = sha(old)
        pilot = '\n'.join(read(DATA).splitlines()[:PILOT_IMAGES])+'\n'
        pilot_path = directory / 'pilot_images.jsonl'
        if pilot_path.exists():
            require(read(pilot_path) == pilot, 'Pilot input changed')
        else:
            pilot_path.write_text(pilot, encoding='utf-8')
        protocol = {'schema':'mvpg_faithscore_offline_three_model_v1','model_key':key,
            'control_root':str(control),'control_plan_sha256':sha(control/'train/plan.json'),
            'input_sha256':DATA_SHA,'initial_checkpoint':initial,'common_arguments':arguments,
            'fresh_rollouts':5000,'student_presentations':10000,'epochs':2,
            'pilot_images':PILOT_IMAGES,'pilot_presentations':PILOT_IMAGES*2,
            'generation_policy':'original_frozen_base_without_lora',
            'feedback_policy':'once_then_immutable_replay_including_skips','feedback_protocol':plan['feedback'],
            'single_valid_answer_single_adamw_step':True,'image_files_copied':False,
            'source_sha256':{str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*.py')) if '__pycache__' not in p.parts},
            'preserved_control_core_sha256':preserved,'evaluator_sha256':sha(eval_path),
            'control_evaluator_sha256':sha(control/'evaluate_epochs.py'),'supervisor_sha256':sha(Path(__file__)),
            'parallel_reservation_gib':{kind:profile[kind+'_gib'] for kind in
                                       (('collection','training') if amendment else ('collection','training','evaluation'))},
            'gpu_margin_gib':8,'pilot_reservation_adjustment':'max(configured_floor, observed_serial_peak_plus_6GiB)',
            'evaluation_schedule':LEGACY_EVALUATION_POLICY if amendment else EVALUATION_POLICY}
        protocol.update(evaluation_wrapper_metadata(amendment))
        p=directory/'experiment_protocol.json'
        if p.exists():
            require(seal_matches(protocol, json_read(p), amendment), 'Sealed experiment changed; refusing resume')
        else:
            dump(p,protocol)


def completed(root,key,phase):
    path=root/key/'phase_results'/(phase+'.json')
    if not path.is_file():
        return False
    result=json_read(path)
    require(result['status']=='completed',key+' '+phase+' failed; inspect its phase log')
    return True


def pending_phase(root,key):
    return next((phase for phase in PHASES if not completed(root,key,phase)),None)


def aggregate(root):
    rows=[]
    for key in MODELS:
        p=root/key/'epoch_evaluation/epoch_results.json'
        if p.exists():
            result=json_read(p)
            rows.extend(dict(model_key=key,model=MODELS[key]['label'],**row)
                        for row in result.get('epochs',[]) if row.get('status')=='completed')
    dump(root/'results.json',{'schema':'mvpg_faithscore_offline_three_models_results_v1',
        'updated_utc':now(),'expected_completed_epochs':6,'epochs':rows})


def run_queue(root):
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal(root)
        path=root/'queue_state.json'
        state=json_read(path) if path.exists() else {'active':{},'pilot_peak_mib':{},'completed_phases':[]}
        handles={}
        try:
            while True:
                gpu=gpu_memory()
                for key,item in list(state['active'].items()):
                    phase=item['phase']
                    if phase.startswith('pilot_'):
                        kind='collection' if phase=='pilot_corpus' else 'training'
                        peaks=state['pilot_peak_mib'].setdefault(key,{})
                        peaks[kind]=max(peaks.get(kind,0),gpu['used_mib'])
                    result=root/key/'phase_results'/(phase+'.json')
                    if not alive(item['pid']):
                        if key in handles:
                            handles.pop(key).wait()
                        require(result.is_file(),key+' '+phase+' process exited without a durable result')
                        require(completed(root,key,phase),key+' '+phase+' did not complete')
                        state['completed_phases'].append({'model_key':key,'phase':phase,'completed_utc':now()})
                        del state['active'][key]
                    else:
                        cmd=Path('/proc',str(item['pid']),'cmdline').read_bytes().decode(errors='replace')
                        require(str(root) in cmd and phase in cmd and key in cmd,'Active phase PID identity changed')
                all_pilots=all(completed(root,k,'pilot_train') for k in MODELS)
                all_reports=all(completed(root,k,'report') for k in MODELS) if all_pilots else False
                for key in MODELS:
                    if key in state['active']:
                        continue
                    phase=pending_phase(root,key)
                    if not phase_ready(key, phase, state['active'], all_pilots=all_pilots):
                        continue
                    reserve=reservation(key,phase,state)
                    used=sum(item['reserved_mib'] for item in state['active'].values())
                    gpu=gpu_memory()
                    require(reserve<=gpu['total_mib']-8*1024,'A phase cannot fit its measured memory reservation')
                    if not admissible(reserve,used,gpu):
                        continue
                    log=root/key/(phase+'.log')
                    command=[PYTHON,'-u',str(Path(__file__).resolve()),'--root',str(root),'--phase',phase,'--model-key',key]
                    with log.open('ab') as stream:
                        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                            cwd=root/key/'source',env=environment(root/key/'source'),start_new_session=True)
                    handles[key]=child
                    state['active'][key]={'pid':child.pid,'phase':phase,'reserved_mib':reserve,'started_utc':now(),'log':str(log)}
                    dump(path,state)
                done=all(completed(root,k,'evaluate') for k in MODELS) if all_reports else False
                state.update(stage='completed' if done else 'running',pid=os.getpid(),updated_utc=now(),gpu=gpu,
                             all_pilots_completed=all_pilots,all_training_reports_completed=all_reports,
                             evaluation_schedule=EVALUATION_POLICY,
                             evaluation_reservation_mib={key:reservation(key,'evaluate',state) for key in MODELS})
                dump(path,state)
                aggregate(root)
                if done:
                    return
                time.sleep(2)
        except BaseException as exc:
            # Other independent phase children continue; do not kill healthy experiments.
            state.update(stage='failed',updated_utc=now(),error_type=type(exc).__name__,
                         error=str(exc) if isinstance(exc,RuntimeError) else 'Inspect supervisor log')
            dump(path,state)
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--phase',choices=PHASES)
    parser.add_argument('--model-key',choices=tuple(MODELS))
    args=parser.parse_args()
    require(bool(args.phase)==bool(args.model_key),'Specify phase and model key together')
    if args.phase:
        run_phase(args.root.resolve(),args.model_key,args.phase)
    else:
        run_queue(args.root.resolve())


if __name__=='__main__':
    main()
