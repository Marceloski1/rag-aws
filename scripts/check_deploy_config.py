"""Validate CI inputs without loading .env files or printing configuration values.

The optional AWS checks call only STS and describe APIs. They do not test SQL
connectivity to private RDS, read secret values, or provision resources.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Callable, Mapping
from urllib.parse import urlsplit

BASELINE_NAMES = (
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION",
    "PG_HOST", "PG_DATABASE", "PG_USER", "SAM_STACK_NAME",
)
DEPLOYMENT_NAMES = (
    "PG_SECRET_NAME", "APP_SECRET_NAME", "CLOUDFLARE_SECRET_NAME",
    "LAMBDA_SUBNET_IDS", "LAMBDA_SECURITY_GROUP_IDS", "ALLOWED_ORIGIN",
)


def _present(value: str | None) -> bool:
    return bool(value and value.strip())


def _hostname(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return False
    except ValueError:
        pass
    labels = value.split(".")
    return len(labels) >= 2 and len(value) <= 253 and all(
        re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
        for label in labels
    ) and not value.lower().endswith(".localhost")


def _pg_identifier(value: str) -> bool:
    # PostgreSQL quoted names can include Unicode, spaces, hyphens and '@'.
    # Accept them without claiming that the database/user actually exists.
    return value == value.strip() and len(value.encode("utf-8")) <= 63 and all(
        ord(char) >= 32 and ord(char) != 127 for char in value
    )


def validate_baseline(env: Mapping[str, str]) -> dict[str, str]:
    validators: dict[str, Callable[[str], bool]] = {
        "AWS_ACCESS_KEY_ID": lambda value: bool(re.fullmatch(r"(?:AKIA|ASIA)[A-Z0-9]{16}", value)),
        "AWS_SECRET_ACCESS_KEY": lambda value: all(char.isprintable() and not char.isspace() for char in value),
        "AWS_REGION": lambda value: bool(re.fullmatch(r"[a-z]{2}(?:-[a-z]+)+-\d+", value)),
        "PG_HOST": _hostname,
        "PG_DATABASE": _pg_identifier,
        "PG_USER": _pg_identifier,
        "SAM_STACK_NAME": lambda value: bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{0,127}", value)),
    }
    result = {
        name: "missing" if not _present(env.get(name)) else "ok" if validators[name](env[name]) else "invalid"
        for name in BASELINE_NAMES
    }
    if env.get("AWS_ACCESS_KEY_ID", "").startswith("ASIA"):
        result["AWS_SESSION_TOKEN"] = "ok" if _present(env.get("AWS_SESSION_TOKEN")) else "missing"
    return result


def _origin(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return bool(
            parsed.scheme in {"http", "https"} and parsed.hostname
            and "*" not in parsed.hostname
            and not parsed.username and not parsed.password and not parsed.path
            and not parsed.query and not parsed.fragment and parsed.port != 0
            and not any(char.isspace() for char in value)
        )
    except ValueError:
        return False


def validate_deployment(env: Mapping[str, str]) -> dict[str, str]:
    def ids(value: str, prefix: str) -> bool:
        return all(re.fullmatch(rf"{prefix}-(?:[0-9a-f]{{8}}|[0-9a-f]{{17}})", item) for item in value.split(","))
    validators = {
        "PG_SECRET_NAME": lambda value: bool(re.fullmatch(r"[A-Za-z0-9/_+=.@!-]{1,512}", value)),
        "APP_SECRET_NAME": lambda value: bool(re.fullmatch(r"[A-Za-z0-9/_+=.@!-]{1,512}", value)),
        "CLOUDFLARE_SECRET_NAME": lambda value: bool(re.fullmatch(r"[A-Za-z0-9/_+=.@!-]{1,512}", value)),
        "LAMBDA_SUBNET_IDS": lambda value: ids(value, "subnet"),
        "LAMBDA_SECURITY_GROUP_IDS": lambda value: ids(value, "sg"),
        "ALLOWED_ORIGIN": _origin,
    }
    result = {
        name: "missing" if not _present(env.get(name)) else "ok" if validators[name](env[name]) else "invalid"
        for name in DEPLOYMENT_NAMES
    }
    if not _present(env.get("ALLOWED_ORIGIN")):
        result["ALLOWED_ORIGIN"] = "not_configured"
    return result


def check_aws_target(env: Mapping[str, str], *, runner=subprocess.run) -> dict[str, str]:
    result = {
        "AWS_STS": "skipped", "SAM_STACK_TARGET": "skipped", "PG_HOST_RDS_METADATA": "skipped",
        "PG_DATABASE_SQL": "not_verified", "PG_USER_SQL": "not_verified",
    }
    if any(status != "ok" for status in validate_baseline(env).values()):
        return result

    def read(args: list[str]):
        try:
            command = ["aws", "--region", env["AWS_REGION"], *args, "--output", "json", "--no-cli-pager"]
            proc = runner(command, env=dict(env), capture_output=True, text=True, timeout=45, check=False)
            if proc.returncode != 0:
                # Only recognize fixed AWS CLI error identifiers. Never retain
                # or print the surrounding message, resource ARN, or inputs.
                match = re.search(r"An error occurred \(([A-Za-z0-9]+)\) when calling", proc.stderr or "")
                code = match.group(1) if match else ""
                if code in {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation"}:
                    return None, "permission_denied"
                if code in {"ExpiredToken", "ExpiredTokenException", "InvalidClientTokenId", "UnrecognizedClientException", "RequestExpired"}:
                    return None, "credentials_invalid"
                if code == "ValidationError" and args[:2] == ["cloudformation", "describe-stacks"]:
                    return None, "not_found"
                return None, "failed"
            try:
                return json.loads(proc.stdout), "ok"
            except (ValueError, TypeError):
                return None, "invalid_response"
        except Exception:
            # CLI errors, malformed replies and timeouts may contain credentials;
            # report only the fixed check name and status to the caller.
            return None, "failed"

    identity, identity_status = read(["sts", "get-caller-identity"])
    result["AWS_STS"] = identity_status
    if identity_status == "ok" and not (isinstance(identity, dict) and identity.get("Account") and identity.get("Arn")):
        result["AWS_STS"] = "invalid_response"
    if result["AWS_STS"] != "ok":
        return result
    stack, stack_status = read(["cloudformation", "describe-stacks", "--stack-name", env["SAM_STACK_NAME"],
                  "--query", "{Stacks:Stacks[].{StackName:StackName,StackStatus:StackStatus}}"])
    result["SAM_STACK_TARGET"] = stack_status
    if stack_status == "ok":
        rows = stack.get("Stacks") if isinstance(stack, dict) else None
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            result["SAM_STACK_TARGET"] = "invalid_response"
        else:
            result["SAM_STACK_TARGET"] = "ok" if any(row.get("StackName") == env["SAM_STACK_NAME"] for row in rows) else "not_found"
    databases, database_status = read(["rds", "describe-db-instances", "--query", "{DBInstances:DBInstances[].{Endpoint:Endpoint}}"])
    result["PG_HOST_RDS_METADATA"] = database_status
    if database_status == "ok":
        rows = databases.get("DBInstances") if isinstance(databases, dict) else None
        if not isinstance(rows, list):
            result["PG_HOST_RDS_METADATA"] = "invalid_response"
        else:
            addresses = []
            malformed = False
            for row in rows:
                endpoint = row.get("Endpoint") if isinstance(row, dict) else None
                address = endpoint.get("Address") if isinstance(endpoint, dict) else None
                if not isinstance(address, str) or not address:
                    malformed = True
                else:
                    addresses.append(address.lower())
            if env["PG_HOST"].lower() in addresses:
                result["PG_HOST_RDS_METADATA"] = "ok"
            else:
                result["PG_HOST_RDS_METADATA"] = "invalid_response" if malformed else "not_found"
    return result


def main(argv=None, *, env: Mapping[str, str] | None = None, runner=subprocess.run) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "deployment", "all"), default="all")
    parser.add_argument("--aws", action="store_true", help="Read-only checks using existing AWS CLI credentials")
    args = parser.parse_args(argv)
    env = os.environ if env is None else env
    groups: list[tuple[str, dict[str, str]]] = []
    if args.mode in {"baseline", "all"}:
        groups.append(("Baseline configuration", validate_baseline(env)))
        if args.aws:
            groups.append(("Read-only AWS checks", check_aws_target(env, runner=runner)))
    if args.mode in {"deployment", "all"}:
        groups.append(("Deployment configuration", validate_deployment(env)))
    lines = []
    for title, checks in groups:
        lines.append(f"\n{title}")
        lines.extend(f"{name}: {status}" for name, status in checks.items())
    lines.append("\nSQL existence, credentials and private network connectivity are not verified by metadata checks.")
    report = "\n".join(lines) + "\n"
    print(report, end="")
    if path := env.get("GITHUB_STEP_SUMMARY"):
        try:
            with Path(path).open("a", encoding="utf-8") as summary:
                summary.write("```text\n" + report + "```\n")
        except OSError:
            print("GITHUB_STEP_SUMMARY: failed")
            return 1
    return int(any(status not in {"ok", "not_verified", "skipped", "not_configured"} for _, checks in groups for status in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
