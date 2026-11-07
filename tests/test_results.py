import csv
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('summary', ROOT / 'scripts/summarize_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def catalog():
    return json.loads((ROOT / 'results/paper_tables.json').read_text())


def test_paper_export_has_source_and_is_distinct_from_episode_results():
    result = module.paper_summary()
    assert result['record_type'] == 'paper_reported_aggregate'
    assert len(result['source']['sha256']) == 64
    assert result == json.loads((ROOT / 'results/paper_summary.json').read_text())
    assert not list((ROOT / 'results').rglob('*episodes.csv'))
    assert not list((ROOT / 'results').rglob('*episode_metrics.csv'))
    for cohort in ['robotwin50', 'robocasa_pi05', 'qha_heldout']:
        for row in result['cohorts'][cohort]:
            assert 'reported_episodes' in row
            assert 'successes' not in row and 'episode_seed' not in row
    assert all('sr_percent' not in row for row in result['cohorts']['runtime_profiles'])


def test_main_text_rates_agree_with_detailed_paper_tables():
    tables = catalog()['tables']
    # Independent detailed rows vs headline rates, allowing printed rounding.
    for cohort,table_name,policy in [('robotwin50','table8',None),('robocasa_pi05','table10','pi0.5')]:
        groups = defaultdict(list)
        for row in tables[table_name]['rows']:
            if policy and row['policy'] != policy:
                continue
            groups[row['method']].append(row['sr_percent'])
        for row in module.paper_summary()['cohorts'][cohort]:
            assert mean(groups[row['method']]) == pytest.approx(row['sr_percent'], abs=.0051)
    for method,overall in tables['table7']['overall'].items():
        assert mean(row['sr_percent'] for row in tables['table7']['rows'] if row['method']==method) == overall
    hybrid = mean(row['ahs_qha_sr_percent'] for row in tables['table2b']['rows'] if row['task']!='overall')
    assert hybrid == tables['table7']['overall']['ahs_qha']
    for overall in tables['table2a']['overall']:
        for method in ['base','ahs','ahs_qha']:
            values = [row['sr_percent'] for row in tables['table2a']['rows']
                      if row['policy']==overall['policy'] and row['method']==method]
            assert mean(values) == pytest.approx(overall[method], abs=.0051)
    assert len(tables['table8']['rows']) == 200
    assert len(tables['table10']['rows']) == 240


def test_rtc_task_tables_agree_with_all_task_rows():
    for name in ['table13','table14']:
        rows = catalog()['tables'][name]['rows']
        for overall in (row for row in rows if row['task']=='all'):
            per_task = [row for row in rows if row['task']!='all' and row['method']==overall['method']]
            assert len(per_task)==4
            for metric in ['sr_0_percent','sr_100_percent','sr_200_percent']:
                assert mean(row[metric] for row in per_task) == overall[metric]
            # Task rows are already rounded, so their mean has two rounding errors.
            for metric in ['calls_ep','infer_s_ep','mean_age_s']:
                assert mean(row[metric] for row in per_task) == pytest.approx(overall[metric],abs=.0101)


def test_result_reference_checksums():
    ledger=json.loads((ROOT/'results/source_ledger.json').read_text())
    assert ledger['record_type']=='paper_reported_aggregate'
    for record in ledger['files']:
        assert hashlib.sha256((ROOT/record['file']).read_bytes()).hexdigest()==record['sha256']


def test_duplicate_seed_rejected(tmp_path):
    path=tmp_path/'bad.csv'
    path.write_text('task,setting,method,episode_seed,success\na,easy,ahs,1,1\na,easy,ahs,1,0\n')
    with pytest.raises(ValueError,match='duplicate'):
        module.summarize(path)


def test_user_episode_outcomes_are_computed_without_paper_substitution(tmp_path):
    path=tmp_path/'runs.csv'
    path.write_text('task,setting,method,episode_seed,success\na,easy,base,1,0\na,easy,base,2,0\n')
    assert module.summarize(path)[0]['sr_percent']==0


def test_equal_task_weight_not_pooled(tmp_path):
    path=tmp_path/'unequal.csv'
    path.write_text('task,setting,method,episode_seed,success\na,easy,ahs,1,1\na,easy,ahs,2,1\nb,easy,ahs,1,0\n')
    assert module.summarize(path)[0]['sr_percent']==50


def test_observation_age_averages_episodes_then_tasks(tmp_path):
    path=tmp_path/'timing.csv'
    path.write_text(
        'task,setting,method,episode_seed,success,wait_s,physics_s,calls,model_infer_s,action_age_sum_s,action_age_count\n'
        'a,easy,ahs,1,1,1,10,2,1,10,10\n'
        'a,easy,ahs,2,0,1,10,2,1,900,100\n'
        'b,easy,ahs,3,0,1,10,2,1,2,1\n'
    )
    result=module.summarize(path)[0]
    # Task a: (1 + 9)/2 = 5, task b: 2, equal-task mean = 3.5.
    assert result['observation_age_mean_s']==3.5
    assert result['wait_percent']==10
