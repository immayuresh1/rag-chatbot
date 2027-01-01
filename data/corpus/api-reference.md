---
title: API Reference
updated: 2026-12-10
---
# API Reference

## Authentication

Send your token in the Authorization header as a bearer token. Create tokens under Settings, then API. Tokens expire after 180 days by default. A token is shown once, when it is created.

## Rate limits

Starter allows 60 requests per minute, Team allows 600 and Enterprise allows 6,000. Limits apply per workspace, not per token. When you go over, the API returns HTTP 429 with a Retry-After header that gives the wait in seconds.

## Pagination

List endpoints return up to 100 items. If there are more, the response includes next_cursor. Pass it back as the cursor parameter. Cursors expire after 10 minutes.

## Webhooks

Webhooks are sent for backup.completed, backup.failed and restore.completed. Each request carries a Tessera-Signature header, an HMAC-SHA256 of the body. Failed deliveries are retried with exponential backoff for 24 hours.

## Starting a backup

POST /v2/sources/{id}/backups starts a backup and returns a job id. Only one backup can run per source at a time. A second request while one is running returns error TS-4009.
