# Host the web page on AWS

The page in `web/` is a static site: HTML, JavaScript and the model files. The reconstruction runs
in each visitor's browser, so there is no server to run or pay for, only storage and traffic.

The setup is the same as latentfader: an S3 bucket serves the files, Cloudflare sits in front of it
for HTTPS and caching, and the bucket only answers Cloudflare's IP addresses. It's described in code
in [`sst.config.ts`](../sst.config.ts) and deployed with [SST](https://sst.dev).

The live site is at [dcgan.roshansidequest.com](https://dcgan.roshansidequest.com/).

## What you need

- An AWS account and an AWS CLI profile for it (`aws configure --profile <name>`).
- A domain on Cloudflare. The default hostname is `dcgan.roshansidequest.com`; change it with
  `SITE_DOMAIN`.
- Node 20 or newer, and pnpm (`npm install -g pnpm`, or `corepack enable`).

## Deploy

```bash
cp .env.example .env      # then edit: SITE_DOMAIN, AWS_PROFILE, AWS_REGION
set -a && source .env && set +a
pnpm install
pnpm sst deploy --stage production
```

The deploy builds the page (`web/`), creates the bucket, and uploads every file. At the end it
prints three outputs:

- `bucket`: the bucket's name (the same as your hostname; S3 needs that for website hosting)
- `websiteEndpoint`: the S3 address to point Cloudflare at
- `cloudflare`: the DNS record to add, spelled out

## Point Cloudflare at it

In the Cloudflare dashboard for your domain:

1. **DNS > Records > Add record**: type `CNAME`, name `dcgan` (or whatever `SITE_DOMAIN` starts
   with), target the `websiteEndpoint` output, proxy status **Proxied** (orange cloud).
   The target is the hostname only, like `dcgan.roshansidequest.com.s3-website.ap-south-1.amazonaws.com`.
   Leave out `http://` and any trailing `/`, or Cloudflare says "Content for CNAME record is invalid".
2. **Rules > Configuration Rules**: for that hostname, set **SSL** to **Flexible**. S3 website
   endpoints only speak plain HTTP, so Cloudflare must talk HTTP to S3 while visitors still get HTTPS.

Opening the S3 address directly gives "403 Forbidden". That's expected: only Cloudflare may read it.

## Updating

Run the deploy command again after any change (for example a newly trained model from
[train-on-mac.md](train-on-mac.md)). Only changed files are uploaded. The page's code has
content-hashed file names and is cached for a year; `index.html` is never cached; model files are
cached for an hour, so a new model reaches everyone within the hour.

## Settings

All from the shell environment (see `.env.example`):

| Variable | Default | What it does |
|---|---|---|
| `SITE_DOMAIN` | `dcgan.roshansidequest.com` | Hostname, and the bucket name |
| `AWS_PROFILE` | (AWS default) | Which AWS credentials to use |
| `AWS_REGION` | `ap-south-1` | Where the bucket lives |
| `EXPECTED_AWS_ACCOUNT_ID` | (empty) | If set, the deploy stops unless the profile points at this account |

## Cost

A few megabytes in S3 and some requests from Cloudflare, which caches most of them. For a hobby
demo that is typically a few cents a month or less; check the AWS billing page to be sure.

## Removing it

```bash
pnpm sst remove --stage production
```

The production stage is protected and set to keep its bucket, so `remove` leaves the bucket in place
to avoid deleting the site by accident. Empty and delete it in the S3 console if you really want it gone.
