# Security and reporting

This research preview assumes trusted agents, simulator code, model artifacts and cluster workers. Use an isolated environment with limited filesystem and network access. Agent processes can inherit environment variables. Keep RPC and inference endpoints on a trusted network. Do not supply personal or production credentials to an experiment.

Use **Security → Report a vulnerability** on GitHub when available. Otherwise, contact a maintainer privately or open an issue asking for a private contact without disclosing the vulnerability. In the private report, include the affected commit, impact, a minimal reproduction and a redacted trace.

If credentials were exposed, revoke them first. Removing a string from the latest commit does not erase existing Git history or copies. The Alpha has no guaranteed response time or long-term support policy.
