#!/usr/bin/env python3
"""Export manuscript-reported aggregates, or summarize an explicitly supplied CSV.

The default output is a paper reference, not a recomputation from episode logs.
Use --episodes PATH only for independent aggregation of your own recorded runs.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def rate(value):
    if value in ('1', 'True', 'true'):
        return 1
    if value in ('0', 'False', 'false'):
        return 0
    raise ValueError(f'invalid outcome: {value!r}')


def equal_task_setting_mean(values, value_fn):
    cells = defaultdict(list)
    for row in values:
        cells[(row['task'], row['setting'])].append(value_fn(row))
    tasks = defaultdict(list)
    for (task, _), cell in cells.items():
        tasks[task].append(mean(cell))
    return mean(mean(settings) for settings in tasks.values())


def summarize(path):
    """Aggregate observed records without adjusting any outcome to paper values."""
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    groups = defaultdict(list)
    identities = set()
    for row in rows:
        setting = row.get('setting', Path(path).stem.split('_')[0])
        identity = (row['task'], setting, row['method'], row.get('extra_ms', ''), row['episode_seed'])
        if identity in identities:
            raise ValueError(f'duplicate episode identity: {identity}')
        identities.add(identity)
        groups[(row['method'], row.get('extra_ms', ''))].append(dict(row, setting=setting))
    output = []
    for (method, delay), values in sorted(groups.items()):
        cells = defaultdict(list)
        for row in values:
            cells[(row['task'], row['setting'])].append(rate(row['success']))
        result = dict(
            method=method,
            extra_ms=int(delay) if delay else None,
            episodes=len(values),
            tasks=len({row['task'] for row in values}),
            sr_percent=100 * equal_task_setting_mean(values, lambda row: rate(row['success'])),
            cell_counts=sorted(set(map(len, cells.values()))),
        )
        if 'wait_s' in values[0]:
            seconds = sum(float(row['physics_s']) for row in values)
            if seconds <= 0 or any(int(row['action_age_count']) <= 0 for row in values):
                raise ValueError('RTC timing requires positive physics time and action counts')
            result.update(
                wait_percent=100 * sum(float(row['wait_s']) for row in values) / seconds,
                wait_s_ep=equal_task_setting_mean(values, lambda row: float(row['wait_s'])),
                calls_ep=equal_task_setting_mean(values, lambda row: float(row['calls'])),
                infer_s_ep=equal_task_setting_mean(values, lambda row: float(row['model_infer_s'])),
                observation_age_mean_s=equal_task_setting_mean(
                    values, lambda row: float(row['action_age_sum_s']) / int(row['action_age_count'])
                ),
            )
        output.append(result)
    return output


def paper_summary():
    """Select printed aggregates and their source tables from the paper catalog."""
    catalog = json.loads((ROOT / 'results/paper_tables.json').read_text())
    if catalog['record_type'] != 'paper_reported_aggregate':
        raise ValueError('Expected a manuscript aggregate catalog')
    tables = catalog['tables']
    cohorts = {}
    for name, benchmark, tasks, episodes in [
        ('robotwin50', 'RoboTwin2.0', 50, 2000),
        ('robocasa_pi05', 'RoboCasa GR1 Tabletop', 24, 1200),
    ]:
        row = next(row for row in tables['table1']['rows']
                   if row['benchmark'] == benchmark and row['policy'] == 'pi0.5'
                   and row['task_count'] == tasks)
        cohorts[name] = [dict(method=method, sr_percent=row[f'{method}_sr_percent'],
                              reported_episodes=episodes, tasks=tasks, source_table='table1')
                         for method in ['base', 'ahs']]
    cohorts['qha_heldout'] = [dict(method=method, sr_percent=value, reported_episodes=400,
                                  tasks=2, source_table='table7')
                             for method, value in tables['table7']['overall'].items()]
    for setting, table_name in [('hard', 'table13'), ('easy', 'table14')]:
        rows = []
        for row in tables[table_name]['rows']:
            if row['task'] != 'all':
                continue
            for delay in [0, 100, 200]:
                cost = row if delay == 200 else next(
                    r for r in tables['table15']['rows']
                    if (r['setting'], r['method'], r['delay_ms']) == (setting, row['method'], delay)
                )
                rows.append(dict(method=row['method'], extra_ms=delay, reported_episodes=400,
                                 tasks=4, sr_percent=row[f'sr_{delay}_percent'],
                                 wait_percent=cost['wait_percent'], wait_s_ep=cost['wait_s_ep'],
                                 calls_ep=cost['calls_ep'], infer_s_ep=cost['infer_s_ep'],
                                 observation_age_mean_s=cost['mean_age_s'],
                                 source_tables=[table_name] if delay == 200 else [table_name, 'table15']))
        cohorts[f'rtc_{setting}'] = rows
    cohorts['runtime_profiles'] = tables['table12']['rows']
    return dict(schema_version=1, record_type='paper_reported_aggregate', source=catalog['source'],
                notes=catalog['notes'], cohorts=cohorts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episodes', type=Path, help='Aggregate a separately supplied episode CSV')
    args = parser.parse_args()
    if args.episodes:
        result = dict(schema_version=1, record_type='episode_recomputed',
                      source=str(args.episodes), rows=summarize(args.episodes))
    else:
        result = paper_summary()
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
