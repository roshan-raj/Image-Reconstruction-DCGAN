/// <reference path="./.sst/platform/config.d.ts" />

/**
 * Hosting for the web demo in web/, on your own AWS account. Same setup as latentfader:
 *
 *   - an S3 bucket that serves the built page as a static website,
 *   - readable only from Cloudflare's IP addresses, so people reach it through Cloudflare
 *     (HTTPS, caching) and not straight from S3,
 *   - no servers, no Lambda: the model runs in each visitor's browser.
 *
 * Deploy (from the repo root, with Node 20+ and pnpm):
 *
 *   pnpm install
 *   AWS_PROFILE=<your profile> pnpm sst deploy --stage production
 *
 * Then in Cloudflare add a proxied CNAME from SITE_DOMAIN to the `websiteEndpoint` output,
 * with SSL mode "Flexible" for that host (S3 website endpoints only speak plain HTTP).
 * Settings come from the shell; see .env.example. Full steps: docs/deploy-aws.md.
 */
const DEFAULT_SITE_DOMAIN = "dcgan.roshansidequest.com";

export default $config({
  app(input) {
    return {
      name: "image-reconstruction-dcgan",
      removal: input?.stage === "production" ? "retain" : "remove",
      protect: input?.stage === "production",
      home: "aws",
      providers: { aws: { region: (process.env.AWS_REGION ?? "ap-south-1") as aws.Region } },
    };
  },
  async run() {
    const { execSync } = await import("node:child_process");
    const { createHash } = await import("node:crypto");
    const fs = await import("node:fs");
    const path = await import("node:path");

    const domain = process.env.SITE_DOMAIN ?? DEFAULT_SITE_DOMAIN; // also the bucket name

    // Optional safety net: set EXPECTED_AWS_ACCOUNT_ID so a wrong AWS_PROFILE can't deploy elsewhere.
    const expectedAccount = process.env.EXPECTED_AWS_ACCOUNT_ID;
    if (expectedAccount) {
      const identity = await aws.getCallerIdentity({});
      if (identity.accountId !== expectedAccount) {
        throw new Error(`Refusing to deploy to account ${identity.accountId}; expected ${expectedAccount}. Check AWS_PROFILE.`);
      }
    }

    // ---- Bucket that serves the page --------------------------------------
    const bucket = new aws.s3.Bucket("Site", {
      bucket: domain, // must equal the Cloudflare hostname: S3 website routing uses the Host header
      forceDestroy: $app.stage !== "production",
    });
    new aws.s3.BucketOwnershipControls("SiteOwnership", {
      bucket: bucket.id,
      rule: { objectOwnership: "BucketOwnerEnforced" },
    });
    const publicAccess = new aws.s3.BucketPublicAccessBlock("SitePublicAccess", {
      bucket: bucket.id,
      blockPublicAcls: true,
      ignorePublicAcls: true,
      blockPublicPolicy: false, // the policy below is public, but only for Cloudflare's addresses
      restrictPublicBuckets: false,
    });
    const website = new aws.s3.BucketWebsiteConfiguration("SiteWebsite", {
      bucket: bucket.id,
      indexDocument: { suffix: "index.html" },
      errorDocument: { key: "index.html" },
    });

    const cloudflareIps = await fetchCloudflareIps();
    new aws.s3.BucketPolicy(
      "SitePolicy",
      {
        bucket: bucket.id,
        policy: $jsonStringify({
          Version: "2012-10-17",
          Statement: [
            {
              Sid: "CloudflareRead",
              Effect: "Allow",
              Principal: "*",
              Action: "s3:GetObject",
              Resource: $interpolate`${bucket.arn}/*`,
              Condition: { IpAddress: { "aws:SourceIp": cloudflareIps } },
            },
          ],
        }),
      },
      { dependsOn: [publicAccess] },
    );

    // ---- Build the page and upload every file -------------------------------
    if (!$dev) {
      execSync("pnpm install --frozen-lockfile && pnpm --filter ./web build", { stdio: "inherit" });
      const dist = path.resolve("web/dist");
      const walk = (dir: string): string[] =>
        fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
          const p = path.join(dir, e.name);
          return e.isDirectory() ? walk(p) : [p];
        });
      for (const file of walk(dist)) {
        const key = path.relative(dist, file).split(path.sep).join("/");
        new aws.s3.BucketObjectv2(`SiteFile${createHash("sha1").update(key).digest("hex").slice(0, 12)}`, {
          bucket: bucket.id,
          key,
          source: new $util.asset.FileAsset(file),
          contentType: contentType(key),
          cacheControl: cacheControl(key),
        });
      }
    }

    return {
      bucket: bucket.bucket,
      websiteEndpoint: website.websiteEndpoint,
      cloudflare: $interpolate`CNAME ${domain} -> ${website.websiteEndpoint} (proxied, SSL mode Flexible for this host)`,
    };
  },
});

async function fetchCloudflareIps(): Promise<string[]> {
  // Fallback copy of https://api.cloudflare.com/client/v4/ips (Dec 2026), used if the fetch fails.
  const fallback = [
    "173.245.48.0/20", "103.21.244.0/22", "103.22.200.0/22", "103.31.4.0/22", "141.101.64.0/18",
    "108.162.192.0/18", "190.93.240.0/20", "188.114.96.0/20", "197.234.240.0/22", "198.41.128.0/17",
    "162.158.0.0/15", "104.16.0.0/13", "104.24.0.0/14", "172.64.0.0/13", "131.0.72.0/22",
    "2400:cb00::/32", "2606:4700::/32", "2803:f800::/32", "2405:b500::/32", "2405:8100::/32",
    "2a06:98c0::/29", "2c0f:f248::/32",
  ];
  try {
    const r = await fetch("https://api.cloudflare.com/client/v4/ips");
    const j: any = await r.json();
    const ips = [...(j?.result?.ipv4_cidrs ?? []), ...(j?.result?.ipv6_cidrs ?? [])];
    return ips.length ? ips : fallback;
  } catch {
    return fallback;
  }
}

function contentType(key: string): string {
  const ext = key.slice(key.lastIndexOf(".") + 1).toLowerCase();
  return (
    {
      html: "text/html; charset=utf-8",
      js: "text/javascript; charset=utf-8",
      css: "text/css; charset=utf-8",
      json: "application/json",
      svg: "image/svg+xml",
      png: "image/png",
      ico: "image/x-icon",
      woff2: "font/woff2",
      txt: "text/plain; charset=utf-8",
    } as Record<string, string>
  )[ext] ?? "application/octet-stream"; // weights.bin and samples.bin
}

function cacheControl(key: string): string {
  if (key.startsWith("assets/")) return "public, max-age=31536000, immutable"; // file names change with content
  if (key.startsWith("models/")) return "public, max-age=3600"; // same names after retraining, so cache briefly
  return "no-cache"; // index.html
}
