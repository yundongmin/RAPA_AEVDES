import csv
import shutil
import subprocess
import pytest
from aevdes.qc import audit_physio, audit_av, recover, inspect_csv, local_file
from aevdes.data import sha256


def test_physio(tmp_path):
    eeg, bio = tmp_path/'eeg', tmp_path/'bio'
    eeg.mkdir(); bio.mkdir()
    (eeg/'flat.csv').write_text('Time,Ch6,Ch1\n0,3,1\n1,3,2\n')
    (eeg/'empty.csv').write_text('Time,Ch6\n')
    (bio/'valid.csv').write_text('Time,BPM,GSR\n0,66,0.5\n1,67,0.6\n')
    (bio/'bad.csv').write_text('Time,BPM,GSR\n0,66\n')
    result = audit_physio(eeg, bio)
    assert result['summary']['total'] == dict(files=4, with_rows=2, empty=1, unreadable=1, row_presence_rate=.5)
    assert inspect_csv(eeg/'flat.csv')['channels']['Ch6']['flat_candidate']
    assert not inspect_csv(eeg/'flat.csv')['channels']['Ch1']['flat_candidate']


def test_path_guard(tmp_path):
    root = tmp_path/'media'; root.mkdir()
    (tmp_path/'outside').write_text('private')
    with pytest.raises(ValueError):
        local_file(root, '../outside')


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='optional media tools')
def test_media_qc_and_recovery(tmp_path):
    source = tmp_path/'source.mp4'; silent = tmp_path/'silent.wav'
    ffmpeg = shutil.which('ffmpeg')
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=64x64:r=10', '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=16000', '-t', '2', '-c:v', 'libx264', '-c:a', 'aac', str(source)], check=True)
    subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'anullsrc=r=16000:cl=mono', '-t', '2', str(silent)], check=True)
    before = sha256(source)
    manifest = tmp_path/'manifest.csv'
    with manifest.open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['sample_id','participant','split','label_03','label_04','label_05','audio_path','video_path'])
        w.writerow(['a','p1','TRAIN',1,0,0,silent.name,source.name]); w.writerow(['b','p2','TEST',0,1,0,silent.name,source.name])
    result = audit_av(manifest, tmp_path)
    assert result['duplicate_audio'][0]['cross_split']
    assert all('audio_low_peak' in r['flags'] for r in result['records'])
    out = tmp_path/'recovered'
    report = recover(source, .25, 1.25, out)
    assert report['outputs']['segment.wav']['peak_db'] > -80
    assert sha256(source) == before
    assert (out/'recovery.json').is_file()
    with pytest.raises(FileExistsError):
        recover(source, .25, 1.25, out)
    with pytest.raises(ValueError):
        recover(source, 0, 20, tmp_path/'bad')
