# Public API Rate Limits

## Default limits
The public REST API allows 100 requests per minute per API key on the Starter plan and 1,000 requests per minute on the Business plan. Enterprise limits are negotiated per contract.

## Headers
Every response includes the X-RateLimit-Remaining and X-RateLimit-Reset headers. When a client exceeds the limit the API returns HTTP 429 with a Retry-After header.

## Bursts
A token-bucket limiter allows short bursts of up to twice the per-minute limit, refilled continuously.

## Webhooks
Webhook deliveries are retried with exponential backoff for up to 24 hours before the endpoint is marked as failing.
