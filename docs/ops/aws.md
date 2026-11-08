# AWS: S3 bucket and IAM access

One private S3 bucket, `crypto-watch-457663127228`, holds everything that shouldn't live in Git. In the commands below, `BUCKET` stands for that name.

| Prefix | Contents |
|---|---|
| `dvc/` | DVC remote (versioned datasets such as the 90-day backfill) |
| `raw/` | Raw data archive (5-minute and hourly), from the archive job |
| `mlflow/` | MLflow artifacts (models), once the MLflow server exists |

Access:
- **Ops instance** (streamer, MLflow, backups): the IAM **role** `crypto-watch-ops`, read and write. No access keys on the server or in GitHub.
- **CI runner** (`crypto-watch-ci`): its own role, read-only on `dvc/` and `raw/`, plus launching GPU instances ([ci-runner.md](ci-runner.md)).
- **GPU instances:** their own role, read-only on `raw/` ([gpu.md](gpu.md)).
- **Your Mac** (`dvc push` during development): `aws login` with your own console user, which gives temporary credentials. No access keys stored locally.

The instance role uses a bucket-scoped policy. Everything below is in region `us-east-1`.

## 1. Bucket

S3 → **Create bucket**:
- **Name:** `crypto-watch-<your 12-digit account id>` (bucket names are global, so the account id keeps it unique)
- **Object Ownership:** ACLs disabled (default)
- **Block all public access:** on (default)
- **Bucket Versioning:** **Enable**, so overwritten or deleted objects can be recovered
- **Default encryption:** SSE-S3 (default)

## 2. Policy

IAM → Policies → **Create policy** → JSON. Replace `BUCKET` with your bucket name and name the policy `crypto-watch-s3-rw`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListBucket",
      "Effect": "Allow",
      "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
      "Resource": "arn:aws:s3:::BUCKET"
    },
    {
      "Sid": "ReadWriteObjects",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
      "Resource": "arn:aws:s3:::BUCKET/*"
    }
  ]
}
```

There's deliberately no `s3:DeleteObject`: nothing in the pipeline needs to delete, and versioning keeps history if something is overwritten.

## 3. Role for the ops instance

IAM → Roles → **Create role**:
- **Trusted entity:** AWS service → **EC2**
- **Permissions:** `crypto-watch-s3-rw`
- **Name:** `crypto-watch-ops`

Attach it: EC2 → the ops instance → **Actions → Security → Modify IAM role** → `crypto-watch-ops` → Update.

Check from the instance (installs the AWS CLI once):

```bash
ssh crypto-ops
sudo snap install aws-cli --classic
aws sts get-caller-identity          # should show assumed-role/crypto-watch-ops/...
aws s3 ls s3://BUCKET                # empty output, no error
```

The CI runner used to run on this instance and share this role; it now has its own, narrower one ([ci-runner.md](ci-runner.md)).

## 4. Local development credentials

Use AWS CLI v2's `aws login`: sign in through the browser with your console user (with MFA), and the CLI gets temporary credentials. Nothing long-lived is stored on your Mac. The session expires; run `aws login` again when it does.

```bash
brew install awscli                       # v2
aws login --profile crypto-watch          # browser sign-in; choose region us-east-1
aws sts get-caller-identity --profile crypto-watch
aws s3 ls s3://BUCKET --profile crypto-watch
```

DVC reads the login session directly: the project's dev dependencies include `botocore[crt]`, which botocore needs for login credentials.

For tools outside this project whose AWS libraries can't read login sessions, add a profile that asks the CLI for credentials:

```ini
# ~/.aws/config
[profile crypto-watch-process]
region = us-east-1
credential_process = aws configure export-credentials --profile crypto-watch --format process
```

## 5. DVC

The repo's `.dvc/config` points the default remote at `s3://crypto-watch-457663127228/dvc`. Tell DVC which profile to use on your Mac only (this writes to the git-ignored `.dvc/config.local`):

```bash
uv run dvc remote modify --local s3 profile crypto-watch
uv run dvc push
```

On the ops instance and in CI, no profile is set, so DVC uses the instance role.
