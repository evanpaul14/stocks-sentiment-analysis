import { releaseClaim, tryClaim } from "@/lib/db/queries/jobRunLog";

/**
 * Runs fn only if this process wins the (job, date) claim — survives restarts via SQLite.
 * If fn throws, the claim is released so the next trigger (a restart's catch-up, or the
 * admin regenerate route) can retry the same date instead of finding it permanently taken.
 * Never rejects: errors are logged here, since cron callbacks have no one to report to.
 */
export async function runOnceForDate(
  jobName: string,
  runDate: string,
  fn: () => Promise<void>
): Promise<void> {
  if (!tryClaim(jobName, runDate)) {
    console.log(`[cron] ${jobName} already claimed for ${runDate}, skipping`);
    return;
  }
  try {
    await fn();
  } catch (error) {
    releaseClaim(jobName, runDate);
    console.error(`[cron] ${jobName} failed for ${runDate}; claim released for retry`, error);
  }
}
