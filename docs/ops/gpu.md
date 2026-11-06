# GPU training

`.github/workflows/train-gpu.yml` trains the model on an on-demand **g4dn.xlarge** (one NVIDIA T4) and logs the run to MLflow. Nothing runs between trainings, so the GPU costs only while a run is active: about $0.53/hour on demand, a few tens of cents per run.

```
launch (ops runner)          train (GPU instance)                 terminate (ops runner)
───────────────────          ────────────────────                 ──────────────────────
one-time runner token   →    nvidia-smi, CUDA PyTorch check   →   terminate the instance
start g4dn.xlarge            sync raw archive from S3             (runs even if training
wait until runner online     model.train --device cuda             failed or was cancelled)
                             summary → job summary page
```

**Cost and safety guardrails**

- The instance registers a **just-in-time runner**: valid for one job, then gone. Its boot script shuts the machine down after that job, and shutdown terminates it.
- **Hard cap:** the boot script schedules a shutdown 2 hours after boot before doing anything else, so a hung job or a runner that never gets work can't run up a bill.
- If the runner isn't online within 15 minutes, the launch job terminates the instance and fails, instead of leaving a training job queued.
- The `terminate` job runs after training whatever the outcome, including cancellation.
- One run at a time (workflow concurrency); the account's GPU quota (4 vCPUs) fits one g4dn.xlarge anyway.
- The launcher's permissions only allow starting **g4dn.xlarge** instances from Amazon images tagged `Purpose=gpu-training`, and terminating instances with that tag.
- The GPU instance's role can only read `raw/` in the bucket. It reaches MLflow over the VPC with the `pipeline` account.

**CUDA PyTorch** is installed only in the training job: it syncs the locked environment, then reinstalls the same PyTorch version from the CUDA wheel index (`TORCH_CUDA_INDEX`, default `cu128`). Everywhere else (CI, the image, your Mac) uses the CPU build. Training moves the model back to CPU before saving, so the artifact loads anywhere.

**Spot instances** would cost roughly a third, but the account's spot quota for G instances is 0. Request "All G and VT Spot Instance Requests" = 4 in Service Quotas to enable them later.

## Setup

Run these on your Mac with admin AWS credentials (`aws login --profile crypto-watch`; add `--profile crypto-watch` to each `aws` command or `export AWS_PROFILE=crypto-watch`) from the repo root.

1. **Keep CI jobs off the GPU runner.** CI jobs run on `${{ vars.CI_RUNNER || 'self-hosted' }}`. Give the ops runner its own label so a GPU runner waiting for its job can never pick up a CI job: GitHub → repo Settings → Actions → Runners → the ops runner → add the label `crypto-ops`. Then:

   ```bash
   gh variable set CI_RUNNER --body crypto-ops
   ```

2. **Look up the network details** of the ops instance:

   ```bash
   export AWS_DEFAULT_REGION=us-east-1
   OPS_ID=$(aws ec2 describe-instances --filters "Name=tag:Name,Values=crypto-watch-ops" \
     "Name=instance-state-name,Values=running" --query 'Reservations[0].Instances[0].InstanceId' --output text)
   VPC_ID=$(aws ec2 describe-instances --instance-ids $OPS_ID --query 'Reservations[0].Instances[0].VpcId' --output text)
   SUBNET_ID=$(aws ec2 describe-instances --instance-ids $OPS_ID --query 'Reservations[0].Instances[0].SubnetId' --output text)
   OPS_SG=$(aws ec2 describe-instances --instance-ids $OPS_ID --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
   OPS_IP=$(aws ec2 describe-instances --instance-ids $OPS_ID --query 'Reservations[0].Instances[0].PrivateIpAddress' --output text)
   echo "$OPS_ID $VPC_ID $SUBNET_ID $OPS_SG $OPS_IP"
   ```

   If `OPS_ID` is `None`, your instance's Name tag differs; use its ID from the console instead.

3. **Security group for GPU instances** (no inbound rules; outbound open for GitHub, PyPI and S3), and let it reach MLflow on the ops instance:

   ```bash
   GPU_SG=$(aws ec2 create-security-group --group-name crypto-watch-gpu \
     --description "crypto-watch GPU training runners" --vpc-id $VPC_ID --query GroupId --output text)
   aws ec2 authorize-security-group-ingress --group-id $OPS_SG \
     --ip-permissions "IpProtocol=tcp,FromPort=5000,ToPort=5000,UserIdGroupPairs=[{GroupId=$GPU_SG,Description=MLflow from GPU runners}]"
   ```

4. **Role for GPU instances** (read the raw archive, nothing else):

   ```bash
   aws iam create-role --role-name crypto-watch-gpu \
     --assume-role-policy-document file://ops/iam/ec2-trust-policy.json
   aws iam put-role-policy --role-name crypto-watch-gpu --policy-name raw-archive-read \
     --policy-document file://ops/iam/gpu-instance-policy.json
   aws iam create-instance-profile --instance-profile-name crypto-watch-gpu
   aws iam add-role-to-instance-profile --instance-profile-name crypto-watch-gpu --role-name crypto-watch-gpu
   ```

5. **Let the ops instance launch and terminate GPU instances:**

   ```bash
   aws iam put-role-policy --role-name crypto-watch-ops --policy-name gpu-launcher \
     --policy-document file://ops/iam/gpu-launcher-policy.json
   ```

6. **Check the GPU image parameter** exists (prints an AMI ID):

   ```bash
   aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-24.04/latest/ami-id \
     --query Parameter.Value --output text
   ```

   If it doesn't, list the available ones and set the one you want as a variable:

   ```bash
   aws ssm get-parameters-by-path --path /aws/service/deeplearning/ami/x86_64 --recursive \
     --query "Parameters[?contains(Name, 'base-oss-nvidia-driver-gpu-ubuntu')].Name"
   gh variable set GPU_AMI_SSM_PARAM --body <name>
   ```

7. **A token that can register runners.** GitHub → Settings → Developer settings → Fine-grained tokens → Generate: resource owner your account, only the `crypto-watch` repository, permission **Administration: Read and write** (nothing else), expiry 90 days. Then:

   ```bash
   gh secret set RUNNER_ADMIN_TOKEN            # paste the token
   gh secret set MLFLOW_PIPELINE_PASSWORD      # paste the pipeline account's password
   gh variable set GPU_SUBNET_ID --body $SUBNET_ID
   gh variable set GPU_SECURITY_GROUP_ID --body $GPU_SG
   gh variable set MLFLOW_PRIVATE_URI --body "http://$OPS_IP:5000"
   ```

8. **Let MLflow accept connections from the VPC.** On the ops instance, after this code is on `develop`:

   ```bash
   cd /opt/crypto-watch && git pull
   sudo cp ops/systemd/crypto-watch-mlflow.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl restart crypto-watch-mlflow.service
   ```

## Running it

```bash
gh workflow run train-gpu.yml               # or --field register=false to log without registering
gh run watch
```

The run's summary page shows the results table, the evaluation gate and a link to the MLflow run (open the SSH tunnel first). The retraining pipeline (#41) calls this workflow.

To check nothing is left running: `aws ec2 describe-instances --filters Name=tag:Purpose,Values=gpu-training Name=instance-state-name,Values=pending,running --query 'Reservations[].Instances[].InstanceId'` should print `[]`.
