---
title: Security and Privacy
updated: 2026-11-20
---
# Security and Privacy

## Encryption

Data is encrypted on your machine with AES-256-GCM before upload, and sent over TLS 1.3. Each workspace has its own data key. Keys are wrapped by a master key held in a hardware security module and rotated every 90 days.

## Customer-managed keys

Enterprise customers can supply their own key from AWS KMS, Google Cloud KMS or Azure Key Vault. If you revoke the key, Tessera loses access to your data within 15 minutes. If you destroy the key, your backups can never be recovered.

## Where data is stored

You choose a region when you create a workspace: Frankfurt, Virginia, Mumbai or Sydney. Backups stay in that region. A workspace's region cannot be changed later; you have to create a new workspace and back up again.

## Who can see your data

Tessera staff cannot read backup contents. Support engineers can see metadata such as source names, sizes and error logs. Access to metadata needs a ticket number and is recorded in your audit log.

## Certifications

Tessera holds SOC 2 Type II and ISO 27001 certificates. Reports are available under a non-disclosure agreement from the Trust page. Tessera is not certified for HIPAA workloads, and protected health information must not be stored in it.

## Two-factor authentication

Two-factor authentication is required for owners and admins and optional for members. Authenticator apps and hardware security keys are supported. SMS codes are not supported.
