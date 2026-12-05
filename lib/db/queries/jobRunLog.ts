import { sqlite } from "../client";

/**
 * Claims a (job, date) slot. Returns true if this call won the claim (should run),
 * false if another run already claimed it today. Survives process restarts,
 * unlike an in-memory flag — this is the cron dedupe lock.
 */
export function tryClaim(jobName: string, runDate: string): boolean {
  const result = sqlite
    .prepare(
      "INSERT OR IGNORE INTO job_run_log (job_name, run_date) VALUES (?, ?)"
    )
    .run(jobName, runDate);
  return result.changes > 0;
}

/** Gives up a claim (e.g. after the job failed) so a later run can retry the same date. */
export function releaseClaim(jobName: string, runDate: string): void {
  sqlite
    .prepare("DELETE FROM job_run_log WHERE job_name = ? AND run_date = ?")
    .run(jobName, runDate);
}
