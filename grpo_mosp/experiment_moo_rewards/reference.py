"""Import immutable inputs from a completed Qwen MOO reward run."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .. import eval_baselines as evaluation


def copy_verified(source, output, hashes):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        for name, expected in hashes.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Invalid archived artifact path: {name}')
            target = output / relative
            if target.exists():
                if evaluation.file_hash(target) != expected:
                    raise ValueError(f'Imported artifact changed: {target}')
                continue
            staged = Path(temporary) / 'artifact'
            shutil.copyfile(source / relative, staged)
            if evaluation.file_hash(staged) != expected:
                raise ValueError(f'Archived artifact changed: {source / relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)


def prepare_data(reference, output, settings, graph):
    source = reference / 'data'
    archive_path = source / 'manifest.json'
    archive = json.loads(archive_path.read_text())
    expected = dict(graph_generation=graph,
                    counts=dict(train=settings['train_graphs'], validation=settings['validation_graphs']),
                    seed=settings['data_seed'], k=max(settings['curriculum'] + settings['eval_ks']))
    if archive['spec'] != expected:
        raise ValueError('Training graph settings differ from the reference run')
    manifest = dict(archive, imported_from=str(archive_path),
                    archive_manifest_sha256=evaluation.file_hash(archive_path))
    directory = output / 'data'
    target = directory / 'manifest.json'
    if target.exists() and json.loads(target.read_text()) != manifest:
        raise ValueError('Saved dataset provenance differs from the reference run')
    copy_verified(source, directory, archive['files'])
    if not target.exists():
        evaluation.write_json(target, manifest)


def import_suite(config, output):
    source = Path(config['reference_run']) / 'moo_rewards_suite'
    archive_path = source / 'suite_manifest.json'
    archive = json.loads(archive_path.read_text())
    if evaluation.digest(archive['config']) != archive['config_id']:
        raise ValueError('Archived suite configuration changed')
    if evaluation.suite_design(config) != evaluation.suite_design(archive['config']):
        raise ValueError('Held-out suite settings differ from the reference run')
    exclusions = {path: evaluation.file_hash(path) for path in evaluation.excluded_paths(config)}
    archived_exclusions = {Path(path).name: digest for path, digest in archive['excluded_files'].items()}
    if {Path(path).name: digest for path, digest in exclusions.items()} != archived_exclusions:
        raise ValueError('Training and validation files differ from the reference suite exclusions')
    copy_verified(source, output, {'suite.jsonl': archive['suite_id'],
        'transcripts.jsonl': archive['transcripts_id'], **archive['graph_images']})
    fields = ('suite_id', 'transcripts_id', 'rejections', 'graphs', 'graph_presentations',
              'weighting', 'primary_budget_multiplier', 'graph_images')
    return dict({key: archive[key] for key in fields}, config=config, config_id=evaluation.digest(config),
                phase=config['phase'], excluded_files=exclusions, protocol_sources=evaluation.protocol_sources(),
                imported_from=str(archive_path), archive_manifest_sha256=evaluation.file_hash(archive_path))
