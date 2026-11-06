#!/usr/bin/env bash
# Launch an EC2 GPU instance that registers itself as a one-job GitHub Actions
# runner, then terminates. Run from the launch job in .github/workflows/train-gpu.yml.
#
# Required environment: GITHUB_REPOSITORY, GITHUB_OUTPUT, RUNNER_ADMIN_TOKEN
# (fine-grained token with Administration: write on this repo), RUN_LABEL (the
# label the training job targets), GPU_SUBNET_ID, GPU_SECURITY_GROUP_ID.
set -euo pipefail

: "${GITHUB_REPOSITORY:?}" "${GITHUB_OUTPUT:?}" "${RUNNER_ADMIN_TOKEN:?}" "${RUN_LABEL:?}"
: "${GPU_SUBNET_ID:?}" "${GPU_SECURITY_GROUP_ID:?}"
AMI_PARAM=${GPU_AMI_SSM_PARAM:-/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id}
INSTANCE_TYPE=${GPU_INSTANCE_TYPE:-g4dn.xlarge}
MAX_MINUTES=${GPU_MAX_MINUTES:-120}  # hard cap: the instance terminates after this, whatever happens
RUNNER_VERSION=${RUNNER_VERSION:-2.338.2}
export AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION:-us-east-1}
here=$(cd "$(dirname "$0")" && pwd)

# A just-in-time runner registration: valid for one runner that takes one job.
jit_config=$(
  curl -fsS -X POST \
    -H "Authorization: Bearer $RUNNER_ADMIN_TOKEN" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$GITHUB_REPOSITORY/actions/runners/generate-jitconfig" \
    -d "{\"name\": \"$RUN_LABEL\", \"runner_group_id\": 1, \"labels\": [\"$RUN_LABEL\"]}" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["encoded_jit_config"])'
)

ami=$(aws ssm get-parameter --name "$AMI_PARAM" --query Parameter.Value --output text)
user_data=$(
  sed -e "s|__JIT_CONFIG__|$jit_config|" \
    -e "s|__RUNNER_VERSION__|$RUNNER_VERSION|g" \
    -e "s|__MAX_MINUTES__|$MAX_MINUTES|" \
    "$here/user-data.sh"
)
tags="{Key=Project,Value=crypto-watch},{Key=Purpose,Value=gpu-training}"

instance_id=$(
  aws ec2 run-instances \
    --image-id "$ami" \
    --instance-type "$INSTANCE_TYPE" \
    --subnet-id "$GPU_SUBNET_ID" \
    --security-group-ids "$GPU_SECURITY_GROUP_ID" \
    --iam-instance-profile Name=crypto-watch-gpu \
    --instance-initiated-shutdown-behavior terminate \
    --metadata-options HttpTokens=required \
    --tag-specifications \
    "ResourceType=instance,Tags=[{Key=Name,Value=crypto-watch-gpu},{Key=RunLabel,Value=$RUN_LABEL},$tags]" \
    "ResourceType=volume,Tags=[$tags]" \
    --user-data "$user_data" \
    --query 'Instances[0].InstanceId' --output text
)
echo "Launched $INSTANCE_TYPE $instance_id ($ami) for runner $RUN_LABEL"
echo "instance-id=$instance_id" >>"$GITHUB_OUTPUT"

# Wait for the runner to come online. A training job waiting for a runner that
# never arrives would sit queued for a day, so give up (and terminate) instead.
deadline=$((SECONDS + ${GPU_BOOT_MINUTES:-15} * 60))
until [ "$(
  curl -fsS -H "Authorization: Bearer $RUNNER_ADMIN_TOKEN" \
    -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$GITHUB_REPOSITORY/actions/runners?name=$RUN_LABEL" |
    python3 -c 'import json, sys; r = json.load(sys.stdin)["runners"]; print(r[0]["status"] if r else "")'
)" = "online" ]; do
  if [ "$SECONDS" -ge "$deadline" ]; then
    echo "::error::Runner $RUN_LABEL didn't come online; terminating $instance_id"
    aws ec2 terminate-instances --instance-ids "$instance_id" >/dev/null
    exit 1
  fi
  sleep 15
done
echo "Runner $RUN_LABEL is online after $SECONDS seconds"
