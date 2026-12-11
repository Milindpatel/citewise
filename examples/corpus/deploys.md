# Deployment Process

## Pipeline
All services deploy through the Argo CD pipeline. A merge to the main branch builds a container image, runs the integration suite and promotes the release to staging automatically.

## Production releases
Production deploys use a canary that receives 5 percent of traffic for 30 minutes. If error rate or p95 latency regress by more than 10 percent, the canary is rolled back automatically.

## Change freeze
There is a change freeze from December 20 to January 3 every year. During the freeze only SEV1 fixes may be deployed, and they need approval from a director.

## Rollbacks
Any engineer may roll back a production deploy without asking permission. Run the rollback from the Argo CD dashboard and post a note in #deploys explaining why.
