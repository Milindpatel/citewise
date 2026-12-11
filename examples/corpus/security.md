# Security and Access

## Accounts
Every account must use single sign-on through Okta with a hardware security key. SMS one-time codes are not allowed as a second factor.

## Production access
Engineers do not have standing access to production databases. Request just-in-time access through the Teleport portal; grants expire after four hours and every session is recorded.

## Secrets
Secrets live in HashiCorp Vault. Never commit credentials to Git; a pre-commit hook and GitHub secret scanning block pushes that contain keys.

## Reporting
Report a suspected phishing email or lost laptop to security@northwind.example within one hour.
