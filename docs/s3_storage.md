# S3 storage (Module 9.4)

AWS S3 is the second DVC remote, named `s3`. DagsHub (`origin`) stays the default remote.
Both hold the same data, so the project does not depend on one service.

## The bucket

| Setting | Value |
|---|---|
| Name | `lahore-smog-dvc-456` |
| Region | `ap-southeast-2` (Sydney) |
| Public access | **All blocked** |
| Versioning | Off |
| Encryption | SSE-S3 (the default) |
| Access | Only the IAM user `smog-deployer`, limited to this bucket (`aws/iam-policy.json`: `DvcBucketList`, `DvcBucketObjects`) |

## Folder structure

```
s3://lahore-smog-dvc-456/
└── dvc/                      <- the DVC remote (url in .dvc/config)
    └── files/md5/<xx>/<hash> <- DVC stores every file under its hash, not its name
```

- Everything DVC pushes goes under `dvc/`. Nothing is stored by hand, and no other folder is used.
- The file names are hashes, so the bucket cannot be read without the `.dvc` files and `dvc.lock` in Git.
- First push on 2026-12-07: 1,227 files, about 20 MB.

## Use

```bash
dvc push -r s3      # upload the data
dvc pull -r s3      # download it (for example on a new machine)
dvc status -c -r s3 # check that the cache and the bucket match
```

The Airflow task `version_data` also runs `dvc push -r s3` (see `docs/airflow_runs.md`).

## Credentials

The remote URL and region are in `.dvc/config`. The access key is **not** in Git. Each person adds their own key
to `.dvc/config.local`, which is ignored by Git:

```bash
dvc remote modify --local s3 access_key_id <ACCESS_KEY_ID>
dvc remote modify --local s3 secret_access_key <SECRET_ACCESS_KEY>
```

Never paste a key into a file that is committed, a screenshot or a chat. If a key is shown by mistake,
delete it in IAM and create a new one.

## Cost

About 20 MB in S3 Standard costs well below one cent per month. The account is on the free plan with credits,
and the $5 budget alert from Module 9.1 still applies.

## Clean up

Do this when the project ends (see Module 11.2):

1. S3 > `lahore-smog-dvc-456` > **Empty** (type the confirmation text).
2. Back on the bucket list, select the bucket > **Delete** (type the bucket name).
3. Delete the laptop access key of `smog-deployer` in IAM.
4. Remove the `s3` remote locally: `dvc remote remove s3`.

The data is still in DagsHub (`origin`), so nothing is lost.
