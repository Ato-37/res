"""Validate completed token-drop shards without aggregating interim effects."""
import hashlib
import json
from pathlib import Path


def load_done(paths, expected):
    done = set()
    sources = []
    for path in paths:
        path = Path(path)
        raw = path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            raise ValueError('Partial last line in resume input')
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not rows or 'meta' not in rows[0]:
            raise ValueError('Resume metadata missing')
        meta = rows[0]['meta']
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f'Resume metadata mismatch: {key}')
        for row in rows[1:]:
            if 'failure' in row or 'meta' in row:
                raise ValueError('Failure or extra metadata in resume input')
            number = row['video_number']
            if type(number) is not int or not expected['skip'] < number <= expected['skip'] + expected['n']:
                raise ValueError('Resume row outside frozen cohort')
            if number in done:
                raise ValueError('Duplicate completed video')
            if set(row['conditions']) != set(expected['conditions']):
                raise ValueError('Incomplete conditions')
            if any(len(values) != expected['reps'] for values in row['conditions'].values()) or len(row['parity']) != expected['reps']:
                raise ValueError('Incomplete repetitions')
            done.add(number)
        sources.append({'sha256':hashlib.sha256(raw).hexdigest(), 'completed_rows':len(rows)-1, 'script_sha256':meta.get('script_sha256')})
    return done, sources
