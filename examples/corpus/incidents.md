# Incident Severity Levels

## SEV1
A SEV1 is a full outage of a customer-facing product or confirmed data loss. A SEV1 requires an incident commander to be named within 10 minutes and a status page update within 20 minutes. Executives are notified automatically.

## SEV2
A SEV2 is a major degradation affecting a significant share of customers, such as checkout latency above five seconds. Status page updates are required every 60 minutes until resolved.

## SEV3
A SEV3 is a minor issue with a known workaround. It is tracked as a ticket and fixed during business hours.

## Postmortems
Every SEV1 and SEV2 gets a blameless postmortem. The draft must be published within five business days and reviewed in the weekly reliability meeting. Action items are tracked in Jira with the label postmortem.
