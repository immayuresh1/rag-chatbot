---
title: Backup and Restore Guide
updated: 2026-12-01
---
# Backup and Restore Guide

## How backups work

The first backup of a source is a full copy. Every later backup is incremental: the agent splits files into blocks of about 4 MB, fingerprints each block, and uploads only blocks that changed. Each backup still appears as a complete restore point.

## Restoring files

Open the source, choose a restore point, select files and press Restore. You can restore to the original location or to a new folder. Restoring to the original location overwrites newer files, so the console asks you to type the source name to confirm.

## Restoring a database

Tessera supports point-in-time restore for PostgreSQL 13 and later and MySQL 8. The database is always restored to a new instance, never over the running one. Point-in-time restore needs the Team or Enterprise plan.

## Restore speed

A typical restore runs at 200 to 400 MB per second within one region. Restoring to a different region is limited to about 80 MB per second. Backups older than 90 days sit in cold storage and take up to 4 hours to become available before the restore starts.

## Testing your backups

Run a restore drill every quarter. Under Settings, then Drills, you can schedule an automatic drill that restores a random sample of files to a temporary location, compares checksums and emails a report. Drills do not count against your storage.

## Deleting backups

A deleted backup goes to the recycle bin for 7 days and can be recovered by an admin. With immutable backups turned on, nobody can delete a backup before its retention ends, including Tessera staff.
