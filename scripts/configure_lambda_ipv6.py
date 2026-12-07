"""Prepare existing Lambda networking for IPv6 HTTPS, preserving IPv4.

Read-only by default. --apply is required for network changes. Lambda settings
remain owned by SAM; deploy its Ipv6AllowedForDualStack change after this script.
Uses the AWS CLI and Python standard library; never reads environment secrets.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import subprocess
import sys
import time


class ConfigurationError(RuntimeError):
    pass


class Aws:
    def __init__(self, args):
        self.profile, self.region, self.apply = args.profile, args.region, args.apply

    def call(self, service, operation, *, write=False, **params):
        if write and not self.apply:
            raise ConfigurationError("Write attempted without --apply")
        command = ["aws", service, operation, "--profile", self.profile,
                   "--region", self.region, "--output", "json", "--no-cli-pager"]
        for key, value in params.items():
            command.append("--" + key.replace("_", "-"))
            if value is True:
                continue
            if isinstance(value, (dict, list)):
                command.append(json.dumps(value))
            else:
                command.append(str(value))
        env = dict(os.environ, AWS_PAGER="", AWS_CLI_AUTO_PROMPT="off")
        result = subprocess.run(command, capture_output=True, env=env, timeout=60)
        if result.returncode:
            # Only metadata/network calls are made; never print entire responses.
            error = result.stderr.decode("utf-8", "replace").strip()
            raise ConfigurationError(f"{service} {operation}: {error}")
        return json.loads(result.stdout) if result.stdout.strip() else {}


def wait_for(fetch, description, seconds=180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = fetch()
        if result:
            return result
        time.sleep(2)
    raise ConfigurationError(f"Timed out waiting for {description}; rerun to resume")


def ipv6_associations(resource):
    return [item for item in resource.get("Ipv6CidrBlockAssociationSet", [])
            if item["Ipv6CidrBlockState"]["State"] != "disassociated"]


def associated_networks(resource):
    items = ipv6_associations(resource)
    for item in items:
        state = item["Ipv6CidrBlockState"]["State"]
        if state not in ("associated", "associating"):
            raise ConfigurationError(f"IPv6 association in unexpected state: {state}")
    return [ipaddress.IPv6Network(item["Ipv6CidrBlock"]) for item in items
            if item["Ipv6CidrBlockState"]["State"] == "associated"]


def egress_rules(aws, vpc):
    groups = aws.call("ec2", "describe-security-groups", filters=[
        {"Name": "vpc-id", "Values": [vpc]}])["SecurityGroups"]
    rules = aws.call("ec2", "describe-security-group-rules", filters=[
        {"Name": "group-id", "Values": [g["GroupId"] for g in groups]}
    ])["SecurityGroupRules"]
    return [r for r in rules if r["IsEgress"]]


def all_ipv6(rule):
    return rule.get("CidrIpv6") == "::/0" and rule["IpProtocol"] == "-1"


def https_ipv6(rule):
    return rule.get("CidrIpv6") == "::/0" and (
        rule["IpProtocol"] == "-1" or (
            rule["IpProtocol"] == "tcp" and
            rule.get("FromPort", 65536) <= 443 <= rule.get("ToPort", -1)))


def acl_requirements(acl):
    """Add only missing IPv6 rules; never bypass existing explicit IPv6 denies."""
    entries = acl["Entries"]
    if any(e.get("Ipv6CidrBlock") and e["RuleAction"] == "deny" and
           e["RuleNumber"] < 32767 for e in entries):
        raise ConfigurationError(f"{acl['NetworkAclId']} has explicit IPv6 denies; inspect manually")
    requested = [(True, "6", {"From": 443, "To": 443}),
                 (False, "6", {"From": 1024, "To": 65535}),
                 (True, "58", {"Type": -1, "Code": -1}),
                 (False, "58", {"Type": -1, "Code": -1})]
    missing = []
    for outbound, protocol, ports in requested:
        covered = False
        for entry in entries:
            if (entry["Egress"] != outbound or entry["RuleAction"] != "allow" or
                    entry.get("Ipv6CidrBlock") != "::/0"):
                continue
            if entry["Protocol"] == "-1":
                covered = True
            elif entry["Protocol"] == protocol:
                current = entry.get("PortRange" if protocol == "6" else "IcmpTypeCode", {})
                if protocol == "6":
                    covered = current.get("From", 65536) <= ports["From"] and current.get("To", -1) >= ports["To"]
                else:
                    covered = current.get("Type") == -1 and current.get("Code") == -1
            if covered:
                break
        if not covered:
            used = {e["RuleNumber"] for e in entries if e["Egress"] == outbound}
            used.update(r[3] for r in missing if r[0] == outbound)
            number = next((n for n in range(110, 32767) if n not in used), None)
            if number is None:
                raise ConfigurationError(f"No free ACL rule number: {acl['NetworkAclId']}")
            missing.append((outbound, protocol, ports, number))
    return missing


def discover(aws, stack_name):
    resources = aws.call("cloudformation", "list-stack-resources", stack_name=stack_name)["StackResourceSummaries"]
    functions = {r["LogicalResourceId"]: r["PhysicalResourceId"] for r in resources
                 if r["ResourceType"] == "AWS::Lambda::Function"}
    if "ApiFunction" not in functions:
        raise ConfigurationError("Stack has no ApiFunction Lambda")
    configs = {name: aws.call("lambda", "get-function-configuration", function_name=physical)["VpcConfig"]
               for name, physical in functions.items()}
    vpc = configs["ApiFunction"].get("VpcId")
    if not vpc or any(c.get("VpcId") != vpc for c in configs.values()):
        raise ConfigurationError("All stack Lambdas must already use the API's VPC")
    subnet_ids = {s for c in configs.values() for s in c["SubnetIds"]}
    group_ids = {s for c in configs.values() for s in c["SecurityGroupIds"]}
    subnets = aws.call("ec2", "describe-subnets", filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]
    tables = aws.call("ec2", "describe-route-tables", filters=[{"Name": "vpc-id", "Values": [vpc]}])["RouteTables"]
    main = next(t for t in tables if any(a.get("Main") for a in t["Associations"]))
    subnet_tables = {s: next((t for t in tables if any(a.get("SubnetId") == s for a in t["Associations"])), main)
                     for s in subnet_ids}
    target_tables = {t["RouteTableId"]: t for t in subnet_tables.values()}
    gateways = aws.call("ec2", "describe-egress-only-internet-gateways")["EgressOnlyInternetGateways"]
    gateways = [g for g in gateways if any(a["VpcId"] == vpc and a["State"] == "attached" for a in g["Attachments"])]
    gateway_ids = {g["EgressOnlyInternetGatewayId"] for g in gateways}
    route_gateways = set()
    for table in target_tables.values():
        route = next((r for r in table["Routes"] if r.get("DestinationIpv6CidrBlock") == "::/0"), None)
        if route:
            target = route.get("EgressOnlyInternetGatewayId")
            if target not in gateway_ids or route.get("State") != "active":
                raise ConfigurationError(f"Conflicting ::/0 route in {table['RouteTableId']}; will not replace")
            route_gateways.add(target)
    if len(route_gateways) > 1:
        raise ConfigurationError("Selected route tables use different IPv6 gateways; inspect manually")
    if not route_gateways and len(gateways) > 1:
        raise ConfigurationError("Multiple unselected IPv6 gateways; inspect manually")
    gateway = next(iter(route_gateways), next(iter(sorted(gateway_ids)), None))
    endpoints = aws.call("ec2", "describe-vpc-endpoints", filters=[
        {"Name": "vpc-id", "Values": [vpc]},
        {"Name": "service-name", "Values": [f"com.amazonaws.{aws.region}.s3"]}
    ])["VpcEndpoints"]
    endpoints = [e for e in endpoints if e["VpcEndpointType"] == "Gateway" and e["State"] == "available"]
    if len(endpoints) != 1:
        raise ConfigurationError("Expected exactly one existing available S3 gateway endpoint")
    acls = aws.call("ec2", "describe-network-acls", filters=[{"Name": "vpc-id", "Values": [vpc]}])["NetworkAcls"]
    target_acls = [a for a in acls if any(x["SubnetId"] in subnet_ids for x in a["Associations"])]
    for acl in target_acls:
        acl_requirements(acl)
    attachments = aws.call("ec2", "describe-network-interfaces", filters=[
        {"Name": "group-id", "Values": sorted(group_ids)}])["NetworkInterfaces"]
    vpc_info = aws.call("ec2", "describe-vpcs", vpc_ids=[vpc])["Vpcs"][0]
    vpc_networks = associated_networks(vpc_info)
    if vpc_networks and not any(n.is_global and n.prefixlen <= 64 for n in vpc_networks):
        raise ConfigurationError("Existing VPC IPv6 CIDRs do not support public IPv6 egress")
    for subnet in subnets:
        networks = associated_networks(subnet)
        if subnet["SubnetId"] in subnet_ids and any(not n.is_global for n in networks):
            raise ConfigurationError(f"{subnet['SubnetId']} has private IPv6; inspect manually")
    return dict(vpc=vpc, vpc_info=vpc_info, subnets=subnets, subnet_ids=subnet_ids,
                group_ids=group_ids, tables=target_tables, gateway=gateway,
                endpoint=endpoints[0], acls=target_acls, attachments=attachments,
                rules=egress_rules(aws, vpc))


def show_plan(state):
    print("Shared security group attachments (IPv6 egress affects these resources):")
    for eni in state["attachments"]:
        print(f"  {eni['NetworkInterfaceId']} {eni.get('InterfaceType', '')} {eni['SubnetId']}")
    print(f"VPC: {state['vpc']}; Lambda security groups: {', '.join(sorted(state['group_ids']))}")
    print("Plan: preserve all IPv4 CIDRs/routes/rules and subnet auto-assignment settings.")
    print("  Reuse public IPv6 CIDR or associate Amazon-provided /56; assign free /64 per Lambda subnet:")
    for subnet in state["subnets"]:
        if subnet["SubnetId"] in state["subnet_ids"]:
            cidrs = [str(n) for n in associated_networks(subnet)]
            print(f"    {subnet['SubnetId']}: {', '.join(cidrs) if cidrs else 'needs IPv6 /64'}")
    print(f"  Egress-only gateway: {state['gateway'] or 'create'}; ensure ::/0 in {', '.join(sorted(state['tables']))}")
    print("  Ensure IPv6 TCP 443 egress; preserve existing rules; remove only auto-all rules added by this run.")
    for acl in state["acls"]:
        print(f"  {acl['NetworkAclId']}: {len(acl_requirements(acl))} missing IPv6 HTTPS/return/ICMP rules (recheck defaults after CIDR association)")
    missing = sorted(set(state["tables"]) - set(state["endpoint"]["RouteTableIds"]))
    print(f"  S3 gateway {state['endpoint']['VpcEndpointId']}: add route tables {', '.join(missing) or 'none'}")
    print("  Lambda configuration stays under SAM; no function updates are performed here.")


def configure(aws, state):
    vpc = state["vpc"]
    before = {r["SecurityGroupRuleId"] for r in state["rules"]}
    created_vpc_cidr = not ipv6_associations(state["vpc_info"])
    if created_vpc_cidr:
        aws.call("ec2", "associate-vpc-cidr-block", write=True, vpc_id=vpc,
                 amazon_provided_ipv6_cidr_block=True)

    def ready_vpc():
        info = aws.call("ec2", "describe-vpcs", vpc_ids=[vpc])["Vpcs"][0]
        networks = associated_networks(info)
        return networks if networks and len(networks) == len(ipv6_associations(info)) else None

    networks = wait_for(ready_vpc, "VPC IPv6 CIDR")
    networks = [n for n in networks if n.is_global and n.prefixlen <= 64]
    if not networks:
        raise ConfigurationError("No public IPv6 VPC CIDR suitable for internet egress")
    # VPC association may add all-IPv6 SG rules automatically. Remove only new,
    # description-free default all rules; never remove a rule present at startup.
    if created_vpc_cidr:
        for rule in egress_rules(aws, vpc):
            if (rule["GroupId"] in state["group_ids"] and all_ipv6(rule) and
                    rule["SecurityGroupRuleId"] not in before and not rule.get("Description")):
                aws.call("ec2", "revoke-security-group-egress", write=True,
                         group_id=rule["GroupId"], security_group_rule_ids=[rule["SecurityGroupRuleId"]])
    subnets = aws.call("ec2", "describe-subnets", filters=[{"Name": "vpc-id", "Values": [vpc]}])["Subnets"]
    used = [ipaddress.IPv6Network(a["Ipv6CidrBlock"]) for s in subnets
            for a in ipv6_associations(s) if a.get("Ipv6CidrBlock")]
    for subnet in sorted(subnets, key=lambda s: s["SubnetId"]):
        if subnet["SubnetId"] not in state["subnet_ids"]:
            continue
        existing = ipv6_associations(subnet)
        if not existing:
            candidate = next((n for pool in networks for n in pool.subnets(new_prefix=64)
                              if not any(n.overlaps(taken) for taken in used)), None)
            if candidate is None:
                raise ConfigurationError("No free public IPv6 /64 in VPC")
            aws.call("ec2", "associate-subnet-cidr-block", write=True,
                     subnet_id=subnet["SubnetId"], ipv6_cidr_block=str(candidate))
            used.append(candidate)
        elif not all(ipaddress.IPv6Network(a["Ipv6CidrBlock"]).is_global for a in existing):
            raise ConfigurationError(f"{subnet['SubnetId']} has private IPv6; inspect manually")

    def ready_subnets():
        current = aws.call("ec2", "describe-subnets", subnet_ids=sorted(state["subnet_ids"]))["Subnets"]
        return all(associated_networks(s) and all(a["Ipv6CidrBlockState"]["State"] == "associated"
                   for a in ipv6_associations(s)) for s in current)

    wait_for(ready_subnets, "Lambda subnet IPv6 CIDRs")
    gateway = state["gateway"]
    if not gateway:
        gateway = aws.call("ec2", "create-egress-only-internet-gateway", write=True,
                           vpc_id=vpc)["EgressOnlyInternetGateway"]["EgressOnlyInternetGatewayId"]
    for table_id in sorted(state["tables"]):
        current = aws.call("ec2", "describe-route-tables", route_table_ids=[table_id])["RouteTables"][0]
        route = next((r for r in current["Routes"] if r.get("DestinationIpv6CidrBlock") == "::/0"), None)
        if route and (route.get("EgressOnlyInternetGatewayId") != gateway or route.get("State") != "active"):
            raise ConfigurationError(f"Conflicting ::/0 route in {table_id}; stopped without replacing")
        if not route:
            aws.call("ec2", "create-route", write=True, route_table_id=table_id,
                     destination_ipv6_cidr_block="::/0", egress_only_internet_gateway_id=gateway)
    current_rules = egress_rules(aws, vpc)
    for group in sorted(state["group_ids"]):
        if not any(r["GroupId"] == group and https_ipv6(r) for r in current_rules):
            aws.call("ec2", "authorize-security-group-egress", write=True, group_id=group,
                     ip_permissions=[{"IpProtocol": "tcp", "FromPort": 443, "ToPort": 443,
                                      "Ipv6Ranges": [{"CidrIpv6": "::/0", "Description": "RAG HTTPS IPv6 egress"}]}])
    current_acls = aws.call("ec2", "describe-network-acls", network_acl_ids=[a["NetworkAclId"] for a in state["acls"]])["NetworkAcls"]
    for acl in current_acls:
        for outbound, protocol, ports, number in acl_requirements(acl):
            params = {"network_acl_id": acl["NetworkAclId"], "rule_number": number,
                      "protocol": protocol, "rule_action": "allow", "ipv6_cidr_block": "::/0",
                      "port_range" if protocol == "6" else "icmp_type_code": ports}
            params["egress" if outbound else "no_egress"] = True
            aws.call("ec2", "create-network-acl-entry", write=True, **params)
    endpoint_id = state["endpoint"]["VpcEndpointId"]
    endpoint = aws.call("ec2", "describe-vpc-endpoints", vpc_endpoint_ids=[endpoint_id])["VpcEndpoints"][0]
    missing = sorted(set(state["tables"]) - set(endpoint["RouteTableIds"]))
    if missing:
        # Add only; leave its policy, address type and other route tables intact.
        aws.call("ec2", "modify-vpc-endpoint", write=True, vpc_endpoint_id=endpoint_id,
                 add_route_table_ids=missing)
    print("Network prepared. Deploy SAM next, then verify HTTPS from the actual Lambda.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="dev")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--stack-name", default="rag-hibrido")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Read-only plan (default)")
    mode.add_argument("--apply", action="store_true", help="Apply additive network changes; does not update Lambda")
    args = parser.parse_args()
    try:
        aws = Aws(args)
        identity = aws.call("sts", "get-caller-identity")
        print(f"Account {identity['Account']} / {args.region} / {args.stack_name}")
        state = discover(aws, args.stack_name)
        show_plan(state)
        if args.apply:
            configure(aws, state)
        else:
            print("PLAN ONLY: no AWS changes. Run again with --apply to prepare networking.")
        return 0
    except (ConfigurationError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
