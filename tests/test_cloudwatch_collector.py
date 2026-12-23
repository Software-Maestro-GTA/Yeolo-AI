"""Check the standalone Lightsail collector patch against its classify excerpt."""

import json
import runpy
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

PATCH = Path(__file__).resolve().parents[1] / 'scripts' / 'cloudwatch_errors.patch'
EXCERPT = """import json
import re

def classify(service, line):
    if service == 'ai':
        obj = json.loads(line)
        failed = obj.get('event') == 'request_completed' and obj.get('outcome') == 'failure'
        item = {'operation': obj.get('operation')}
        if re.fullmatch('[0-9a-f]{32}', str(obj.get('request_id'))):
            item['request_id'] = obj['request_id']
        return item
    if service == 'be':
        return {'kind': 'job_course_failure'}
"""


@pytest.fixture(scope='module')
def classify(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str, str], dict]:
    """Load only the fixed test excerpt with the repository patch applied."""
    root = tmp_path_factory.mktemp('collector')
    script = root / 'cloudwatch_errors.py'
    script.write_text(EXCERPT)
    subprocess.run(['git', 'apply', str(PATCH)], cwd=root, check=True)
    return runpy.run_path(str(script))['classify']


def test_collector_projects_only_bounded_course_failure_details(classify):
    event = {
        'event': 'request_completed', 'outcome': 'failure', 'operation': 'course_generation',
        'request_id': 'f' * 32, 'draft_round': 3, 'total_days': 4,
        'missing_slots': [
            None, {'day': True, 'lunch': 1}, {'day': 5, 'lunch': 1}, {'day': 1, 'dinner': '1'},
            {'day': 1, 'lunch': 1, 'name': 'private'}, {'day': 2, 'sightseeing': 3, 'dinner': True},
            {'day': 3, 'dinner': 1, 'sightseeing': 4}, {'day': 4, 'lunch': 1},
        ],
        'meal_rejections': {
            'place_id_mismatch': 2, 'maps_timeout': 9999, 'draft_failed': 0, 'repeated_candidate': -1,
            'local_name_not_found': 10000, 'duplicate_place_id': True, 'no_candidate': '1',
            'maps_api_error': {'raw': 'private'}, 'private': 123,
        },
    }
    assert classify('ai', json.dumps(event)) == {
        'operation': 'course_generation', 'request_id': 'f' * 32, 'draft_round': 3, 'total_days': 4,
        'missing_slots': [{'day': 1, 'lunch': 1}, {'day': 2, 'sightseeing': 3}, {'day': 3, 'dinner': 1}],
        'meal_rejections': {'place_id_mismatch': 2, 'maps_timeout': 9999},
    }


@pytest.mark.parametrize('changes', [
    {'operation': 'taste_analysis'}, {'outcome': 'success'}, {'event': 'request_started'},
    {'draft_round': 4, 'total_days': 101, 'missing_slots': {}, 'meal_rejections': []},
    {'draft_round': True, 'total_days': 1.5, 'missing_slots': [], 'meal_rejections': None},
])
def test_collector_omits_inapplicable_fields(classify, changes):
    event = {
        'event': 'request_completed', 'outcome': 'failure', 'operation': 'course_generation',
        'draft_round': 2, 'total_days': 4, 'missing_slots': [{'day': 3, 'lunch': 1}],
        'meal_rejections': {'both_names_not_found': 3},
    } | changes
    assert classify('ai', json.dumps(event)) == {'operation': event['operation']}
    assert classify('be', json.dumps(event)) == {'kind': 'job_course_failure'}
