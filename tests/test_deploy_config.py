import json
import subprocess

import pytest

from scripts.check_deploy_config import (
    BASELINE_NAMES, DEPLOYMENT_NAMES, check_aws_target, main,
    validate_baseline, validate_deployment,
)


def baseline():
    return {
        "AWS_ACCESS_KEY_ID": "AKIA" + "A" * 16,
        "AWS_SECRET_ACCESS_KEY": "synthetic-secret-never-print",
        "AWS_REGION": "us-east-2", "PG_HOST": "rag-db.example.rds.amazonaws.com",
        "PG_DATABASE": "rag", "PG_USER": "rag_user", "SAM_STACK_NAME": "rag-hibrido",
    }


def deployment():
    return {
        "PG_SECRET_NAME": "rds!db-example", "APP_SECRET_NAME": "rag/app",
        "CLOUDFLARE_SECRET_NAME": "rag/cloudflare", "LAMBDA_SUBNET_IDS": "subnet-0123456789abcdef0",
        "LAMBDA_SECURITY_GROUP_IDS": "sg-0123456789abcdef0", "ALLOWED_ORIGIN": "https://frontend.example",
    }


def test_reports_all_seven_missing_values_together():
    result = validate_baseline({})
    assert {name for name in BASELINE_NAMES if result[name] == "missing"} == set(BASELINE_NAMES)


@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_whitespace_values_are_missing(value):
    assert validate_baseline({key: value for key in BASELINE_NAMES})["PG_USER"] == "missing"


@pytest.mark.parametrize("name,value", [
    ("PG_HOST", "localhost"), ("PG_HOST", "https://db.example.com"),
    ("PG_HOST", "127.0.0.1"), ("PG_HOST", "db.example.com password=hidden"),
    ("PG_DATABASE", "bad\nname"), ("PG_USER", "bad\x00name"),
    ("AWS_REGION", "not a region"), ("SAM_STACK_NAME", "invalid_stack"),
    ("AWS_SECRET_ACCESS_KEY", "bad\nsecret"), ("AWS_SECRET_ACCESS_KEY", "bad\x00secret"),
])
def test_invalid_config_is_reported_without_values(name, value):
    env = baseline(); env[name] = value
    result = validate_baseline(env)
    assert result[name] == "invalid"
    assert value not in json.dumps(result)


def test_database_identifiers_allow_existing_non_master_application_users():
    env = baseline(); env.update(PG_USER="app-user@example", PG_DATABASE="datos-prueba")
    assert validate_baseline(env)["PG_USER"] == "ok"
    assert validate_baseline(env)["PG_DATABASE"] == "ok"


def test_temporary_credentials_require_session_token():
    env = baseline(); env["AWS_ACCESS_KEY_ID"] = "ASIA" + "A" * 16
    assert validate_baseline(env)["AWS_SESSION_TOKEN"] == "missing"
    env["AWS_SESSION_TOKEN"] = "synthetic-session-token"
    assert validate_baseline(env)["AWS_SESSION_TOKEN"] == "ok"


def test_additional_configuration_is_separate_and_complete():
    assert all(validate_baseline(baseline())[name] == "ok" for name in BASELINE_NAMES)
    assert validate_deployment({}) == {
        name: "not_configured" if name == "ALLOWED_ORIGIN" else "missing" for name in DEPLOYMENT_NAMES
    }
    assert validate_deployment(deployment()) == {name: "ok" for name in DEPLOYMENT_NAMES}


@pytest.mark.parametrize("origin", [None, "", " \t"])
def test_origin_can_be_left_unconfigured_without_blocking_deployment(origin):
    env = {**baseline(), **deployment()}
    if origin is None:
        env.pop("ALLOWED_ORIGIN")
    else:
        env["ALLOWED_ORIGIN"] = origin
    assert validate_deployment(env)["ALLOWED_ORIGIN"] == "not_configured"
    assert main(["--mode", "deployment"], env=env) == 0
    assert main(["--mode", "all"], env=env) == 0


def test_optional_origin_does_not_make_other_deployment_settings_optional():
    env = deployment()
    env.pop("ALLOWED_ORIGIN")
    env.pop("PG_SECRET_NAME")
    assert validate_deployment(env)["PG_SECRET_NAME"] == "missing"
    assert main(["--mode", "deployment"], env=env) == 1


@pytest.mark.parametrize("name,value", [
    ("ALLOWED_ORIGIN", "*"), ("ALLOWED_ORIGIN", "https://good.example/path"),
    ("ALLOWED_ORIGIN", "https://*.example.com"),
    ("ALLOWED_ORIGIN", "https://user:secret@example.com"),
    ("LAMBDA_SUBNET_IDS", "subnet-invalid"), ("LAMBDA_SECURITY_GROUP_IDS", "wrong-id"),
])
def test_additional_config_rejects_invalid_origin_and_network_ids(name, value):
    env = deployment(); env[name] = value
    assert validate_deployment(env)[name] == "invalid"


def fake_aws(*, stack_exists=True, host_matches=True, authenticated=True):
    def run(command, **kwargs):
        # Only this read-only API surface is permitted by the preflight.
        service = next((name for name in ["sts", "cloudformation", "rds"] if name in command), None)
        operation = command[command.index(service) + 1]
        allowed = {"sts": "get-caller-identity", "cloudformation": "describe-stacks", "rds": "describe-db-instances"}
        assert operation == allowed[service]
        assert kwargs["capture_output"] is True
        if service == "sts":
            data = {"Account": "123456789012", "Arn": "arn:aws:iam::123456789012:role/test"}
            ok = authenticated
        elif service == "cloudformation":
            data = {"Stacks": [{"StackName": "rag-hibrido", "StackStatus": "UPDATE_COMPLETE"}]}
            ok = stack_exists
        else:
            data = {"DBInstances": [{"Endpoint": {"Address": "rag-db.example.rds.amazonaws.com" if host_matches else "another.example.com"}, "MasterUsername": "postgres"}]}
            ok = True
        return subprocess.CompletedProcess(command, 0 if ok else 1, json.dumps(data), "raw-error-must-not-print")
    return run


def test_online_checks_auth_target_and_rds_metadata_without_claiming_sql_connectivity():
    result = check_aws_target(baseline(), runner=fake_aws())
    assert result["AWS_STS"] == "ok"
    assert result["SAM_STACK_TARGET"] == "ok"
    assert result["PG_HOST_RDS_METADATA"] == "ok"
    assert result["PG_DATABASE_SQL"] == "not_verified"
    assert result["PG_USER_SQL"] == "not_verified"


def test_online_checks_reject_wrong_database_target_and_missing_stack():
    result = check_aws_target(baseline(), runner=fake_aws(stack_exists=False, host_matches=False))
    assert result["SAM_STACK_TARGET"] == "failed"
    assert result["PG_HOST_RDS_METADATA"] == "not_found"


def test_authentication_failure_skips_other_aws_checks():
    result = check_aws_target(baseline(), runner=fake_aws(authenticated=False))
    assert result["AWS_STS"] == "failed"
    assert result["SAM_STACK_TARGET"] == "skipped"


def test_malformed_database_endpoint_fails_without_traceback():
    regular = fake_aws()
    def malformed(command, **kwargs):
        if "rds" in command:
            return subprocess.CompletedProcess(command, 0, '{"DBInstances":[{"Endpoint":null}]}', "")
        return regular(command, **kwargs)
    result = check_aws_target(baseline(), runner=malformed)
    assert result["PG_HOST_RDS_METADATA"] == "invalid_response"


@pytest.mark.parametrize("error_code,status", [
    ("AccessDenied", "permission_denied"),
    ("AccessDeniedException", "permission_denied"),
    ("UnauthorizedOperation", "permission_denied"),
    ("ExpiredToken", "credentials_invalid"),
    ("InvalidClientTokenId", "credentials_invalid"),
    ("UntrustedSecretMarker", "failed"),
])
def test_rds_cli_errors_have_safe_distinct_statuses(error_code, status, capsys):
    regular = fake_aws()
    def denied(command, **kwargs):
        if "rds" in command:
            error = f"An error occurred ({error_code}) when calling the DescribeDBInstances operation: secret-never-print"
            return subprocess.CompletedProcess(command, 254, "", error)
        return regular(command, **kwargs)
    result = check_aws_target(baseline(), runner=denied)
    assert result["PG_HOST_RDS_METADATA"] == status
    assert main(["--mode", "baseline", "--aws"], env=baseline(), runner=denied) == 1
    captured = capsys.readouterr()
    assert "secret-never-print" not in captured.out + captured.err
    assert "UntrustedSecretMarker" not in captured.out + captured.err


def test_successful_rds_response_with_no_matching_host_is_failure_not_permission_denial(capsys):
    assert main(["--mode", "baseline", "--aws"], env=baseline(), runner=fake_aws(host_matches=False)) == 1
    assert "PG_HOST_RDS_METADATA: not_found" in capsys.readouterr().out


def test_invalid_rds_json_has_distinct_status_and_does_not_echo_contents():
    regular = fake_aws()
    def malformed(command, **kwargs):
        if "rds" in command:
            return subprocess.CompletedProcess(command, 0, "secret-invalid-json-never-print", "")
        return regular(command, **kwargs)
    result = check_aws_target(baseline(), runner=malformed)
    assert result["PG_HOST_RDS_METADATA"] == "invalid_response"


def test_cli_never_prints_values_or_exception_messages(capsys):
    env = baseline(); env.update(deployment())
    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic-secret-never-print")
    assert main(["--mode", "baseline", "--aws"], env=env, runner=unavailable) == 1
    output = capsys.readouterr().out
    for value in env.values():
        assert value not in output
    assert "AWS_STS: failed" in output


def test_missing_summary_path_is_reported_without_the_path_or_traceback(tmp_path, capsys):
    env = baseline()
    env["GITHUB_STEP_SUMMARY"] = str(tmp_path / "do-not-print-this-path" / "summary.md")
    assert main(["--mode", "baseline"], env=env) == 1
    captured = capsys.readouterr()
    assert "GITHUB_STEP_SUMMARY: failed" in captured.out
    assert "do-not-print-this-path" not in captured.out + captured.err


def test_cli_writes_only_names_and_statuses_to_github_summary(tmp_path, capsys):
    path = tmp_path / "summary.md"
    env = baseline(); env["GITHUB_STEP_SUMMARY"] = str(path)
    assert main(["--mode", "baseline"], env=env) == 0
    summary = path.read_text(encoding="utf-8")
    assert "PG_USER: ok" in summary
    assert all(value not in summary for name, value in env.items())
