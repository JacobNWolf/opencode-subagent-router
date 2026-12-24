import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';

import { DEFAULT_COST_WEIGHT } from './runtime';
import {
  computeStats,
  formatEvalReport,
  formatStatsReport,
  readAnalyticsRuns,
  replayUtilityEval,
} from './telemetry/analytics';
import { defaultTelemetryDbPath } from './telemetry/db';
import { DEFAULT_AGGREGATE_MIN_SAMPLES } from './telemetry/utility';

const CLI_HELP = `Usage: opencode-subagent-router <stats|eval> [options]

  stats                     Show routing success rates, Wilson CIs, TTFT, cache hits, and cost
  eval                      Replay aggregate per-model/agent outcomes offline (vector-neighbor routing not replayed)

Options:
  --db <path>               Path to telemetry SQLite DB (default: ~/.local/share/opencode/subagent-router.db)
  --days <n>                Limit to runs from the last N days
  --lambda <n>              Cost weight for eval replay (default: ${DEFAULT_COST_WEIGHT})
  --min-samples <n>         Minimum samples for eval replay (default: ${DEFAULT_AGGREGATE_MIN_SAMPLES})
  --json                    Print JSON output
  --help                    Show this help`;

function parseFiniteFlag(raw: string | undefined, name: string): number | undefined {
  if (raw === undefined) {
    return undefined;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new Error(`Expected --${name} to be a valid number.`);
  }
  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    throw new Error(`Expected --${name} to be a finite number.`);
  }
  return value;
}

function parsePositiveNumber(raw: string | undefined, name: string): number | undefined {
  const value = parseFiniteFlag(raw, name);
  if (value !== undefined && value <= 0) {
    throw new Error(`Expected --${name} to be a positive number.`);
  }
  return value;
}

function parsePositiveInteger(raw: string | undefined, name: string): number | undefined {
  const value = parseFiniteFlag(raw, name);
  if (value !== undefined && (!Number.isInteger(value) || value < 1)) {
    throw new Error(`Expected --${name} to be a positive integer.`);
  }
  return value;
}

function parseCostWeight(raw: string | undefined): number | undefined {
  const value = parseFiniteFlag(raw, 'lambda');
  if (value !== undefined && (value < 0 || value > 2)) {
    throw new Error('Expected --lambda to be a number between 0 and 2.');
  }
  return value;
}

export function runTelemetryCli(argv: ReadonlyArray<string>): string {
  const { values, positionals } = parseArgs({
    args: [...argv],
    options: {
      db: { type: 'string' },
      days: { type: 'string' },
      lambda: { type: 'string' },
      'min-samples': { type: 'string' },
      json: { type: 'boolean' },
      help: { type: 'boolean' },
    },
    allowPositionals: true,
  });

  const command = positionals[0];
  if (values.help) {
    return CLI_HELP;
  }
  if (command !== 'stats' && command !== 'eval') {
    throw new Error(CLI_HELP);
  }

  const dbPath = values.db ? resolve(values.db) : defaultTelemetryDbPath();
  if (!existsSync(dbPath)) {
    throw new Error(`Telemetry database not found at ${dbPath}.`);
  }

  const days = parsePositiveNumber(values.days, 'days');
  const runs = readAnalyticsRuns(dbPath, { days });

  if (command === 'stats') {
    const report = computeStats(runs);
    return values.json ? JSON.stringify(report, null, 2) : formatStatsReport(report);
  }

  const costWeight = parseCostWeight(values.lambda);
  const minSamples = parsePositiveInteger(values['min-samples'], 'min-samples');
  const report = replayUtilityEval(runs, { costWeight, minSamples });
  return values.json ? JSON.stringify(report, null, 2) : formatEvalReport(report);
}
