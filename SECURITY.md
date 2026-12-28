# Security and reporting

This research preview assumes trusted agents, simulator code, model artifacts and cluster workers. Use an isolated environment with limited filesystem and network access. Agent processes can inherit environment variables. Keep RPC and inference endpoints on a trusted network. Do not supply personal or production credentials to an experiment.

Report a suspected vulnerability privately to the repository owner or a maintainer through the private channel used for access. Use GitHub private vulnerability reporting if it is enabled. Include the affected commit, impact, minimum reproduction and a redacted trace. Do not open a public issue with exploit details or secrets.

If credentials were exposed, revoke them first. Removing a string from the latest commit does not erase existing Git history or copies. The Alpha has no guaranteed response time or long-term support policy.
