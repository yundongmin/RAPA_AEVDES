"""Local, non-destructive QC and explicit segment recovery for AV research data.

Public reconstruction of checks, not the original historical QC scripts.
Reports contain private paths/IDs/hashes: keep them local.
"""
import argparse
import csv
import json
import math
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from .data import read_manifest, sha256


def tool(name):
    exe = shutil.which(name)
    if not exe:
        raise RuntimeError(f'{name} is required on PATH')
    return exe


def run(args, timeout=120):
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=timeout)


def local_file(root, value):
    path = (Path(root) / value.replace('\\', '/')).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError(f'File missing or outside media root: {value}')
    return path


def probe(path):
    result = json.loads(run([tool('ffprobe'), '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(path)]).stdout)
    duration = float(result['format']['duration'])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid media duration')
    return {'duration_s': duration, 'streams': [s['codec_type'] for s in result['streams']]}


def peak_db(path):
    result = run([tool('ffmpeg'), '-nostdin', '-hide_banner', '-i', str(path), '-map', '0:a:0', '-af', 'volumedetect', '-f', 'null', '-'])
    match = re.search(r'max_volume:\s*(-?\d+(?:\.\d+)?|-inf)\s*dB', result.stderr)
    if not match:
        raise ValueError('No volume measurement')
    value = float(match.group(1))
    return value if math.isfinite(value) else None


def audit_av(manifest, root, silence_db=-80., duration_tolerance=1.):
    """Audit manifest-linked pairs; flag, never discard or change labels."""
    if not math.isfinite(silence_db) or silence_db > 0 or not math.isfinite(duration_tolerance) or duration_tolerance < 0:
        raise ValueError('Invalid QC thresholds')
    tool('ffmpeg'); tool('ffprobe')
    rows = read_manifest(manifest)
    if not {'audio_path', 'video_path'}.issubset(rows[0]):
        raise ValueError('AV QC requires audio_path and video_path fields')
    hashes = defaultdict(list)
    results = []
    for row in rows:
        record = {'sample_id': row['sample_id'], 'split': row['split'], 'flags': []}
        for kind in ('audio', 'video'):
            try:
                path = local_file(root, row[kind+'_path'])
                info = probe(path)
                info['sha256'] = sha256(path)
                if kind == 'audio':
                    hashes[info['sha256']].append((row['sample_id'], row['split']))
                if kind not in info['streams']:
                    record['flags'].append(f'missing_{kind}_stream')
                if 'audio' in info['streams']:
                    info['peak_db'] = peak_db(path)
                    if info['peak_db'] is None or info['peak_db'] <= silence_db:
                        record['flags'].append(f'{kind}_low_peak')
                elif kind == 'video':
                    record['flags'].append('video_no_audio_track')
                record[kind] = info
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                record['flags'].append(f'{kind}_inspection_failed')
                record[kind+'_error'] = str(exc)
        if 'audio' in record and 'video' in record:
            delta = abs(record['audio']['duration_s'] - record['video']['duration_s'])
            record['duration_difference_s'] = delta
            if delta > duration_tolerance:
                record['flags'].append('duration_mismatch')
        results.append(record)
    duplicates = [{'sha256': digest, 'samples': [s for s, _ in members],
                   'cross_split': len({split for _, split in members}) > 1}
                  for digest, members in hashes.items() if len(members) > 1]
    return dict(scope='manifest-linked file QC; no semantic or synchronization guarantee',
                silence_db=silence_db, duration_tolerance_s=duration_tolerance,
                pairs=len(rows), flagged_pairs=sum(bool(r['flags']) for r in results),
                duplicate_audio=duplicates, records=results)


def inspect_csv(path, flat_tolerance=0.):
    """Count nonblank records; numeric channel constancy is a review flag only."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        if not columns or len(set(columns)) != len(columns):
            raise ValueError('Missing or duplicate CSV headers')
        rows = [r for r in reader if any(str(v or '').strip() for v in r.values())]
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Ragged CSV rows')
    channels = {}
    for col in columns:
        if not re.fullmatch(r'(?:ch\s*\d+|bpm|gsr)', col.strip(), re.I):
            continue
        values = []
        for row in rows:
            try:
                value = float(row[col])
                if math.isfinite(value):
                    values.append(value)
            except (TypeError, ValueError):
                pass
        channels[col] = {'numeric_rows': len(values), 'flat_candidate': len(values) >= 2 and max(values)-min(values) <= flat_tolerance}
    return {'measurement_rows': len(rows), 'has_rows': bool(rows), 'channels': channels}


def audit_physio(eeg, bpm_gsr, flat_tolerance=0.):
    if not math.isfinite(flat_tolerance) or flat_tolerance < 0:
        raise ValueError('Invalid flat tolerance')
    summary, records = {}, []
    seen = set()
    for kind, root in [('EEG', eeg), ('BPM_GSR', bpm_gsr)]:
        root = Path(root)
        if not root.is_dir():
            raise ValueError(f'Not a directory: {root}')
        subset = []
        for path in sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.csv'):
            resolved = path.resolve()
            if resolved in seen or not resolved.is_relative_to(root.resolve()):
                raise ValueError('Overlapping roots or external CSV link')
            seen.add(resolved)
            r = {'sensor': kind, 'file': str(path.relative_to(root))}
            try:
                r.update(inspect_csv(path, flat_tolerance))
            except (OSError, ValueError, csv.Error) as exc:
                r['error'] = str(exc)
            subset.append(r)
        present = sum(r.get('has_rows', False) for r in subset)
        summary[kind] = dict(files=len(subset), with_rows=present,
                             empty=sum(r.get('has_rows') is False for r in subset),
                             unreadable=sum('error' in r for r in subset),
                             row_presence_rate=present/len(subset) if subset else None)
        records.extend(subset)
    n = len(records); present = sum(r.get('has_rows', False) for r in records)
    summary['total'] = dict(files=n, with_rows=present, empty=sum(r.get('has_rows') is False for r in records),
                            unreadable=sum('error' in r for r in records), row_presence_rate=present/n if n else None)
    return dict(scope='record presence and flat-channel flags, not signal validity', flat_tolerance=flat_tolerance,
                summary=summary, records=records)


def recover(source, start, end, out):
    """Explicit manual timestamps; output to a fresh directory; source untouched."""
    source, out = Path(source).resolve(), Path(out)
    info = probe(source)
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= info['duration_s']):
        raise ValueError('Segment outside source duration')
    if not {'audio', 'video'}.issubset(info['streams']):
        raise ValueError('Source must have audio and video')
    exe = tool('ffmpeg')
    out.mkdir(parents=True, exist_ok=False)
    video, audio = out/'segment.mp4', out/'segment.wav'
    run([exe, '-nostdin', '-v', 'error', '-n', '-i', str(source), '-ss', str(start), '-t', str(end-start), '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(video)])
    run([exe, '-nostdin', '-v', 'error', '-n', '-i', str(video), '-map', '0:a:0', '-c:a', 'pcm_s16le', str(audio)])
    result = dict(source_sha256=sha256(source), start_s=start, end_s=end,
                  outputs={p.name: dict(sha256=sha256(p), **probe(p), peak_db=peak_db(p)) for p in (video, audio)},
                  status='candidate; manually verify speech, boundaries, and AV sync before use')
    write_json(out/'recovery.json', result)
    return result


def write_json(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    av = sub.add_parser('av')
    av.add_argument('--manifest', type=Path, required=True)
    av.add_argument('--media-root', type=Path, required=True)
    av.add_argument('--silence-db', type=float, default=-80.)
    av.add_argument('--duration-tolerance', type=float, default=1.)
    ph = sub.add_parser('physio')
    ph.add_argument('--eeg', type=Path, required=True)
    ph.add_argument('--bpm-gsr', type=Path, required=True)
    ph.add_argument('--flat-tolerance', type=float, default=0.)
    rec = sub.add_parser('recover')
    rec.add_argument('--source', type=Path, required=True)
    rec.add_argument('--start', type=float, required=True)
    rec.add_argument('--end', type=float, required=True)
    for p in (av, ph, rec):
        p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.command == 'recover':
        recover(args.source, args.start, args.end, args.out)
    else:
        result = (audit_av(args.manifest, args.media_root, args.silence_db, args.duration_tolerance)
                  if args.command == 'av' else audit_physio(args.eeg, args.bpm_gsr, args.flat_tolerance))
        write_json(args.out, result)
    print(f'Saved local QC output: {args.out}')


if __name__ == '__main__':
    main()
