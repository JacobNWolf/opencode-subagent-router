#!/usr/bin/env bun
/* oxlint-disable no-console -- CLI entry point writes telemetry reports to stdout/stderr. */

import process from 'node:process';

import { runTelemetryCli } from '../src/cli';

try {
  console.log(runTelemetryCli(process.argv.slice(2)));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
