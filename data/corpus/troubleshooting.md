---
title: Troubleshooting and Error Codes
updated: 2026-12-15
---
# Troubleshooting and Error Codes

## TS-1001: Agent offline

The console has not heard from the agent for 10 minutes. Check that the machine is on and that outbound port 443 is open to *.tessera.example. Restart the agent with `tessera-agent restart`.

## TS-2014: Snapshot failed

The agent could not take a consistent snapshot, most often because the disk has less than 10% free space. Free some space and run the backup again. On Windows, also check that the Volume Shadow Copy service is running.

## TS-3007: Checksum mismatch

A block changed between reading and uploading, or was damaged in transit. The agent retries three times on its own. If the error repeats on the same file, the disk may be failing: run a disk health check before anything else.

## TS-4009: Backup already running

Only one backup can run per source. Wait for the running job to finish, or cancel it in the console. If no job is visible, the lock clears by itself after 30 minutes.

## Backups are slow

The first backup is limited by your upload speed. For later backups, check three things: whether the agent has a bandwidth cap under Settings, whether antivirus software scans the agent's cache folder, and whether large files such as virtual disks change completely every day. Excluding the cache folder from antivirus scanning is the most common fix.
