#!/usr/bin/env bash
# Let CloudFront, and only CloudFront, reach production's port 80
# (docs/ops/cloudfront.md):
#
#   bash ops/cloudfront/origin-sg.sh           # create and attach (safe to run again)
#   bash ops/cloudfront/origin-sg.sh --remove  # detach and delete
#
# The rule uses AWS's managed prefix list of CloudFront's origin-facing
# addresses. That list counts as about 55 rules toward a security group's
# limit of 60, more than crypto-watch-production has room for, so it gets a
# group of its own, attached to the production instance next to the others.
# Uses your AWS CLI credentials (an admin user, not the hosts: they have none).
set -euo pipefail

GROUP=crypto-watch-cloudfront-origin
PREFIX_LIST=com.amazonaws.global.cloudfront.origin-facing
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}

instance=$(aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=crypto-watch-production" "Name=instance-state-name,Values=running" \
  --query 'Reservations[0].Instances[0].InstanceId' --output text)
[ "$instance" != None ] || { echo "No running crypto-watch-production instance" >&2; exit 1; }
vpc=$(aws ec2 describe-instances --instance-ids "$instance" \
  --query 'Reservations[0].Instances[0].VpcId' --output text)
attached=$(aws ec2 describe-instances --instance-ids "$instance" \
  --query 'Reservations[0].Instances[0].SecurityGroups[].GroupId' --output text)
group=$(aws ec2 describe-security-groups \
  --filters "Name=group-name,Values=$GROUP" "Name=vpc-id,Values=$vpc" \
  --query 'SecurityGroups[0].GroupId' --output text)

if [ "${1:-}" = --remove ]; then
  if [ "$group" = None ]; then echo "No $GROUP group; nothing to remove."; exit 0; fi
  keep=$(tr '\t' '\n' <<<"$attached" | grep -vx "$group" | tr '\n' ' ')
  # shellcheck disable=SC2086  # one argument per group ID
  aws ec2 modify-instance-attribute --instance-id "$instance" --groups $keep
  aws ec2 delete-security-group --group-id "$group"
  echo "Detached and deleted $GROUP ($group). Production's port 80 is back to the VPC and your IP."
  exit 0
fi

if [ "$group" = None ]; then
  group=$(aws ec2 create-security-group --group-name "$GROUP" --vpc-id "$vpc" \
    --description "HTTP from the CloudFront origin-facing prefix list only" \
    --query GroupId --output text)
  echo "Created $GROUP ($group)"
fi
list=$(aws ec2 describe-managed-prefix-lists --filters "Name=prefix-list-name,Values=$PREFIX_LIST" \
  --query 'PrefixLists[0].PrefixListId' --output text)
if ! aws ec2 describe-security-group-rules --filters "Name=group-id,Values=$group" \
    --query "SecurityGroupRules[?PrefixListId=='$list' && FromPort==\`80\`]" --output text | grep -q .; then
  aws ec2 authorize-security-group-ingress --group-id "$group" \
    --ip-permissions "IpProtocol=tcp,FromPort=80,ToPort=80,PrefixListIds=[{PrefixListId=$list,Description=CloudFront}]" \
    >/dev/null
  echo "Port 80 from $PREFIX_LIST ($list)"
fi
if ! tr '\t' '\n' <<<"$attached" | grep -qx "$group"; then
  # shellcheck disable=SC2086  # one argument per group ID
  aws ec2 modify-instance-attribute --instance-id "$instance" --groups $attached "$group"
  echo "Attached to $instance"
fi
dns=$(aws ec2 describe-instances --instance-ids "$instance" \
  --query 'Reservations[0].Instances[0].PublicDnsName' --output text)
echo
echo "Done. CloudFront's origin domain is: $dns"
