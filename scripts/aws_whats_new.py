#!/usr/bin/env python3
"""Parse AWS What's New RSS, filter to past 24h, classify, write digest."""
from __future__ import annotations
import datetime as dt
import html
import re
import sys
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

RSS = Path("/tmp/aws-rss.xml")
OUT_DIR = Path("/home/ec2-user/research/personal-research-journal/aws-whats-new")

CATEGORIES = [
    ("AI/ML", ["bedrock", "sagemaker", "amazon q ", " q ", "comprehend", "rekognition",
               "agentcore", "polly", "transcribe", "translate", "kendra", "personalize",
               "lex ", "textract", "forecast", "augmented ai", "ai/ml", "model", "llm",
               "generative", "nova", "claude", "gpt-", "anthropic", "openai", "gemma",
               "mistral", "jurassic", "titan ", "guardrail", "ai agent", "agentic",
               # "amazon q" cannot match "Amazon Quick" (\b fails between q and u), so
               # Quick had no keyword and each item drifted to whatever its body
               # name-dropped: most reached AI/ML via "agentic"/"model", but "deny by
               # default" hit a stray " cli" and landed in Developer Tools (flagged
               # 08-13, recurred 08-19) and "no data messages" fell through to 其他.
               # Pinned to AI/ML — where the majority already sit, and where the
               # product's agentic positioning points — so one product stays in one
               # category. (Analytics is the QuickSight-lineage alternative; AI/ML wins
               # on consistency with the digests already written.)
               "amazon quick",
               # Renamed "AWS Quick" on 11-09 ("Amazon Quick is now AWS Quick"); "amazon quick"
               # would stop matching every later item, so the new name joins the same pin.
               "aws quick",
               # AWS DevOps Agent (09-12): "adds support for bidirectional Slack communication" fell
               # through to 其他 with zero hits anywhere, while the only earlier item (06-17,
               # release management preview) reached AI/ML off body words. Two items, two
               # categories. It is one of the Frontier agents, so AI/ML by product positioning
               # and by the one placement already on record; Developer Tools is the
               # subject-domain alternative. Measured: exactly 1 flip, the target, 0 collateral.
               "devops agent",
               # AWS Ops Agent (12-03): seven Ops Agent items in one run filed AI/ML 3 /
               # Management 3 / Security 1, each by whatever body or object word it named
               # (Well-Architected, FinOps, "code change risk"). Earlier Ops Agent rows were
               # 10 of 13 in AI/ML. Pinned with DevOps Agent; \b keeps "devops agent" /
               # "finops agent" from matching it. Measured: feed 4 flips, 1,525 history
               # titles 7 flips, all Ops Agent subjects, 0 collateral.
               "ops agent",
               # AWS Transform (agentic AI migration/modernisation service) had no keyword
               # and its 5 historical items scattered over 4 categories: AI/ML 2 (08-03,
               # 08-28), Database 1 (08-03, "...to Aurora PostgreSQL"), Compute 1 (08-06),
               # Storage 1 (09-03, "...Amazon FSx for NetApp ONTAP support" — the title's
               # object won because the subject matched nothing). Pin to AI/ML: it is the
               # mode, and the product is literally an agentic AI service. Measured over
               # the 100-item feed on 09-04: exactly 1 flip, the target, 0 collateral; a
               # title whose subject is FSx and object is AWS Transform still files Storage
               # (title earliest-keyword rule).
               "aws transform"]),
    ("Compute", ["ec2", "ecs", "eks", "lambda", "fargate", "batch", "outposts",
                 # 10-28: ECR had no keyword (replication backfill fell to 其他).
                 "amazon ecr",
                # 11-11: GameLift had no keyword; 6 items scattered over 其他 / Security /
                # Compute / Management / Storage (11-11 Placement Insights -> Storage via
                # body S3 mentions). Dedicated game-server hosting on EC2; Compute is the
                # plurality and the closest category (AWS files it under Game Tech).
                "gamelift",
                # Amazon EVS (Elastic VMware Service) had no keyword; all 4 historical
                # items (07-24 / 08-28 / 09-11 / 09-22) landed in Compute only because
                # the body name-drops "ec2" -- right category by accident (the
                # Console-to-Code pattern). AWS files EVS under Compute. 09-22: 0 flips.
                "amazon evs", "elastic vmware service",
                # AWS Parallel Computing Service had no keyword (10-01, example #25): the
                # three script-era items scattered across Networking (09-17, body
                # name-drops VPC/subnet) and Storage (10-01, scaling logs land in S3 so
                # the full-text count hands it to Storage 2 > Compute 1). AWS files PCS
                # under Compute (HPC). 10-01: exactly 1 flip in the live feed, 0 collateral.
                "parallel computing service", "aws pcs",
                # Local Zone / new-AZ items name no service in the title, so they fell
                # through to the full-text pass, where category order hands them to
                # AI/ML the moment the body says "model"/"generative" (08-21: a Las
                # Vegas Local Zone GA landed in AI/ML). Same axis choice already made
                # for new AZs on 08-20: infrastructure-footprint items go to Compute
                # rather than getting their own category for n=1. The win here is that
                # the title now decides, instead of whatever the description mentions.
                "local zone", "local zones",
                 "graviton", "auto scaling", "wavelength", "lightsail", "app runner",
                 # "AWS Elastic Beanstalk introduces Cluster Mode to run multiple applications
                 # on shared infrastructure" (09-17) went to Security: the subject had no
                 # keyword, and the full-text count rule gave Security 2 hits (Secrets
                 # Manager, Certificate Manager) over Compute's 2 (EKS, "compute") on table
                 # order — the long-table bias noted 09-01. The two Beanstalk items on record
                 # sat in two categories (Compute 09-01, Security 09-17). AWS files Beanstalk
                 # under Compute. Measured 09-18: exactly 1 flip, 0 collateral.
                 "elastic beanstalk", "beanstalk",
                 "compute ",
                 # End-user computing has no category of its own, so with no entry at
                 # all these drifted by whatever the body name-dropped: WorkSpaces
                 # landed in Management on 07-15, AI/ML on 07-21 and Management on
                 # 08-07. Pin them here (virtual desktops / streamed apps) so the
                 # placement is at least stable across digests.
                 "workspaces", "appstream",
                 # Amazon Linux had no keyword. "Amazon Linux 2027 is now available in
                 # public preview" (09-03) fell to the full-text pass and filed under AI/ML
                 # because the description contains the literal token "AI/ML" — which was
                 # that keyword's only unique (deciding) hit in 100 items, i.e. the one
                 # time it decided anything it was wrong. Subject is the OS, which AWS
                 # lists under Compute/EC2. Measured 09-04: exactly 1 flip, the target,
                 # 0 collateral.
                 "amazon linux",
                 # Deadline Cloud was pinned here on 08-22 (render farm = provisions
                 # and orchestrates worker fleets) explicitly for want of a Media
                 # category. Moved to 媒体服务 on 09-02 — see that category.
                 ]),
    ("Storage", ["s3 ", "amazon s3", "ebs", "efs", "fsx", "aws backup", "storage gateway",
                 "snowball", "snowmobile", "snow family", "data sync", "datasync",
                 # AWS Elastic Disaster Recovery had no keyword; its 5 historical items
                 # landed in 4 categories (Storage 07-15 / 其他 08-11, 08-28 / hand-written
                 # 迁移 08-03 / Compute 09-26 via the title object "graviton"). The AWS
                 # console groups DRS under Storage next to AWS Backup. Measured 09-26 over
                 # the 100-item feed: exactly 1 flip (the target), 0 collateral; "Amazon EC2
                 # now integrates with AWS Elastic Disaster Recovery" keeps Compute.
                 "elastic disaster recovery"]),
    ("Database", ["rds", "aurora", "dynamodb", "elasticache", "redshift", "neptune",
                  "documentdb", "timestream", "qldb", "memorydb", "keyspaces", "aurora dsql"]),
    ("Networking", ["vpc", "cloudfront", "route 53", "route53", "api gateway", "elb",
                    # "load balanc" could never match: _kw_matches appends \b, and
                    # "balancer" has no word boundary after the "c". The plural needs
                    # its own entry for the same reason — AWS headlines the joint
                    # ALB+NLB announcements as "Load Balancers".
                    "load balancer", "load balancers", "load balancing",
                    # ARC (Application Recovery Controller, ex-Route 53 ARC) had no
                    # keyword, so each Region-switch post drifted to whatever it
                    # orchestrates: RDS → Database (08-21), Lambda → Compute (10-15).
                    "arc region switch", "application recovery controller",
                    "direct connect",
                    "global accelerator", "transit gateway",
                    "private link", "privatelink", "app mesh", "cloud map",
                    "interconnect", "cloud wan", "network firewall", "vpn",
                    # AWS Elemental / Media* used to be pinned here (closest existing
                    # home: live video transport, and CloudFront sits here). Moved to
                    # 媒体服务 on 09-02 — see that category for why.
                    ]),
    ("Security", ["iam", "aws sts", "security token service",
                  # STS (11-10: cross-partition federation) had no keyword; its body
                  # name-drops nothing strong beyond IAM, which loses on position to a
                  # stray Management word. STS is IAM's credential service ⟹ Security.
                  "kms", "secrets manager", "guardduty", "inspector", "macie",
                  "waf", "shield", "cognito", "verified access", "verified permissions",
                  "security hub", "detective", "audit manager", "artifact ",
                  # "control tower" lived here until 2026-10-07; moved to Management (AWS
                  # files Control Tower under Management & Governance). First real item:
                  # "AWS Control Tower AFT now supports plan-only customization runs"
                  # (10-05 19:31) filed Security. Measured 10-07 over the 100-item feed:
                  # exactly 1 flip (the target), 0 collateral; "AWS Security Hub now
                  # integrates with AWS Control Tower" still files Security (title position).
                  "firewall", "certificate manager", "acm ",
                  # 2026-09-25: "AWS Network Security Manager is now generally available in
                  # US East (N. Virginia)" — a brand-new service with no keyword; the title
                  # pass had 0 hits and the full-text pass tied Security (waf/shield/firewall)
                  # against Networking (network firewall/load balancer/cloudfront) and let
                  # Networking win. AWS files Network Firewall and its manager under
                  # Security, Identity & Compliance. Measured over the 100-item feed: exactly
                  # 1 flip (the target), 0 collateral.
                  "network security manager",
                  # 2026-09-10: "AWS Private CA EKS add-on and Connector for AD now available
                  # in GovCloud" went to Compute — the subject had no keyword, so the object
                  # `eks` in the title won (same shape as AWS Transform/FSx on 09-04 and MCP
                  # Server/Lambda on 09-05). Full feed: exactly 1 flip, 0 collateral.
                  "private ca", "private certificate authority",
                  # 09-16: "AWS improves regional resiliency for root user sign-in" had no
                  # subject keyword and landed in Management on a passing "cloudtrail"
                  # mention. Root-user sign-in is IAM territory. 1 flip / 0 collateral.
                  "root user",
                  # "AWS Security Agent" (part of AWS Continuum) is a pentesting
                  # service. Without its own entry the title matches nothing and the
                  # item falls through to the description, where a stray "TOTP
                  # support" put it in Management.
                  "security agent", "continuum", "penetration testing",
                  # "AWS Builder ID adds recovery options and multi-factor authentication for
                  # third-party logins" (09-09) went to AI/ML: the subject had no keyword and the
                  # body name-drops "Amazon Quick" (pinned to AI/ML). Builder ID is an identity
                  # profile, so Security. Measured 09-09: exactly 1 flip, 0 collateral.
                  "aws builder id", "builder id"]),
    ("Developer Tools", [# "AWS MCP Server adds a serverless capability for AWS Lambda functions" (09-04)
                         # went to Compute on the title object "lambda"; the subject had no
                         # keyword. Kept narrow ("aws mcp server", not "mcp server") so the
                         # 08-21 "AWS Partner Central agents MCP Server" item keeps AI/ML on
                         # its earlier title hit. Measured 09-05: exactly 1 flip, 0 collateral.
                         "aws mcp server",
                         # AWS Device Farm (11-26): three items in a week landed in three
                         # classes (Management 11-21 / 其他 11-24 / Compute 11-26), each decided
                         # by whatever the description name-dropped. AWS files it under
                         # Developer Tools (mobile/web app testing).
                         "device farm",
                         # "Amazon Corretto 27 is now generally available" (09-17) had no
                         # keyword at all and fell to 其他; the three Corretto items on
                         # record sat in two categories (Management 07-23, 其他 08-19/09-17).
                         # Corretto is Amazon's OpenJDK distribution — a developer tool.
                         # Measured 09-17: exactly 1 flip, 0 collateral.
                         "corretto",
                         # "AWS Builder Center now available as mobile app on iOS and Android"
                         # (09-17) went to Security on the body's "Builder ID" — a keyword I
                         # added 09-09 for a sibling product. First case of one product's
                         # keyword hijacking a related product with a shared name prefix; the
                         # title channel fixes it because "builder center" sits earlier in the
                         # title than "builder id" does in the body. Builder Center is the
                         # developer community portal (07-09 fell to 其他). Measured 09-18:
                         # exactly 1 flip, 0 collateral; "AWS Builder ID now supports passkeys"
                         # stays Security.
                         "builder center",
                         "codebuild", "codepipeline", "codeartifact", "codecommit",
                         "codedeploy", "codestar", "cloud9", "cloudshell", " cli", "sdk",
                         "x-ray", "xray", "cdk", "amplify", "appconfig",
                         # Same drift, but the hijacking name-drop is a plausible one:
                         # Console-to-Code is Amazon Q-powered, so "amazon q" in the
                         # body sent it to AI/ML. The announcement's subject is the
                         # console-to-IaC codegen feature, not the model behind it.
                         "console-to-code",
                         # "AWS announces Nx Plugin for AWS for scaffolding full-stack
                         # applications" (09-09): subject had no keyword; the full-text COUNT
                         # rule gave AI/ML 3 hits (bedrock/agentcore/model) vs Developer Tools 2
                         # (x-ray/cdk) because a scaffolding toolkit name-drops many services.
                         # First observed instance of the known long-table bias noted below the
                         # count rule. Measured 09-09: exactly 1 flip, 0 collateral.
                         "nx plugin",
                         # "AWS Emulator is now available for building and testing AWS
                         # applications locally" (11-11 17:00): new first-party service with
                         # no keyword; full-text count landed it in Database (DynamoDB/RDS
                         # named as emulated services). Its subject is local SDK/CLI testing.
                         # Measured 11-12 over the 100-item feed: exactly 1 flip, 0 collateral.
                         "aws emulator"]),
    ("Analytics", ["athena", "glue", "emr", "kinesis", "msk", "opensearch",
                   "quicksight", "lake formation", "datazone", "data zone",
                   "managed grafana", "managed prometheus",
                   # Managed Service for Apache Flink had no keyword; its three entries
                   # scattered across 其他 (07-20) / AI/ML (07-14, via "AI Agent Skills") /
                   # Storage (11-12, via S3 in the description). AWS files it under
                   # Analytics (ex-Kinesis Data Analytics).
                   "apache flink",
                   # Same drift story as WorkSpaces above. "Clean Rooms" matched no
                   # keyword ("supports" doesn't match the \b-anchored "support "),
                   # so it fell through to the description — and because its launches
                   # almost always mention writing results "to an S3 bucket", it
                   # landed in Storage on 08-12 after being Analytics on 08-03 and in
                   # W17. Pin it: privacy-preserving data collaboration is analytics.
                   "clean rooms", "entity resolution",
                   # Third instance of the same drift: MWAA has no keyword, and its
                   # launches almost always mention writing to "Amazon S3", so
                   # 08-19's PythonOperator/BashOperator item landed in Storage.
                   # AWS itself files Managed Workflows for Apache Airflow under
                   # Analytics. Measured before changing: 2 flips in 100 feed items,
                   # both the intended items, no collateral.
                   "mwaa", "managed workflows", "airflow",
                   # "Apache Iceberg materialized views now support system-managed write
                   # protection" (10-01 21:19) had no title keyword and fell to the full-text
                   # pass, where the description's two "Amazon S3" mentions beat Glue (the
                   # service that actually owns the write path). Iceberg-as-subject items are
                   # Glue/Athena/data-lake announcements; S3 Tables titles still win on their
                   # own earlier "s3 tables" hit (guarded). Measured 10-02 over the 100-item
                   # feed: exactly 1 flip (the target), 0 collateral. Classifier example #26.
                   "apache iceberg"]),
    ("Management", ["cloudformation", "systems manager", "organizations", "config",
                    "cloudtrail", "cloudwatch", "trusted advisor", "service catalog",
                    # "AWS Well-Architected Agent is now available in preview" (10-01 20:00)
                    # had no title keyword and only landed here because its body name-drops
                    # Trusted Advisor / CloudFormation — correct by luck, like EVS (09-22).
                    # AWS files the Well-Architected Tool under Management & Governance.
                    # Measured 10-02: 0 flips in the 100-item feed (pins what was already
                    # drifting to the right place), guards for Bedrock/Config subjects hold.
                    "well-architected",
                    # Moved from Security 2026-10-07 (classifier example #27, see Security).
                    "control tower",
                    "license manager", "compute optimizer",
                    # "support " was meant to catch AWS Support, but _kw_matches strips
                    # the keyword to \bsupport\b — which matches the *ordinary English
                    # verb* in any description ("makes it easier to support mobile deep
                    # linking" put Amazon SES here on 08-15; Amazon Connect's metrics
                    # dashboard landed here the same way). Unlike the WorkSpaces/Clean
                    # Rooms drift above, the culprit isn't a missing service keyword —
                    # it's a keyword that is a common word. Narrow it to the service.
                    # Measured before changing: 2 flips in 100 feed items, both
                    # Management -> 其他, i.e. out of a wrong class into the honest
                    # fallback. "health " left alone: 0 flips, so narrowing it would be
                    # speculative.
                    "aws support", "support plan", "support center",
                    "health ", "cost management",
                    # Same family as "cost management" above: the subject has no keyword,
                    # so "AWS Cost Anomaly Detection supports third-party models on
                    # Amazon Bedrock" was decided by its object and filed under AI/ML.
                    # The title's earliest-keyword rule tracks the subject once the
                    # subject is spellable, so naming it here is enough.
                    "cost anomaly detection",
                    # "AWS Resilience Hub adds three new capabilities" (09-18) went to Compute on a
                    # lone body "eks" (strong-only pass; "generative"/"organizations" are weak).
                    # Subject has no keyword; history 2 items in 2 categories (其他 / Compute).
                    # AWS files it under Management & Governance. Measured 09-19: exactly 1 flip,
                    # 0 collateral; "AWS Config now supports AWS Resilience Hub resource types"
                    # keeps Management, "Amazon EKS now integrates with AWS Resilience Hub" Compute.
                    "resilience hub",
                    # 09-16: "AWS Billing Conductor now supports custom rates..." went to
                    # AI/ML on a single full-text hit — the *verb* "model" ("to model
                    # commercial agreements"). `model` is a common-word keyword like
                    # `health `/`ai/ml`/` cli`/`agentic`: 15/100 hits, 1/100 unique hit,
                    # and the unique one was wrong. Pin the subject; keyword left alone.
                    "billing conductor",
                    # 10-09 (classifier example #28): "AWS Cost Explorer, Budgets, and Dashboards
                    # now support Amazon Bedrock product attributes" went to AI/ML because the
                    # subject had no keyword and the strong object `bedrock` won the title pass
                    # (same shape as Transform/FSx, MCP Server/Lambda, Private CA/EKS). 08-14
                    # rejected a wide `billing`/`cost explorer` set because `billing` dragged a
                    # Connect dashboard in; `cost explorer` alone was never the culprit. Measured
                    # 10-09 over the 100-item feed: exactly 1 flip (the target), and over 736
                    # historical titles 2 flips (the target + "AWS Budgets now supports email
                    # verification..." 其他 -> Management, i.e. out of the fallback into the right
                    # class). Guards: "Amazon Bedrock now integrates with AWS Cost Explorer" stays
                    # AI/ML, "AWS Config now supports AWS Cost Explorer resource types" Management.
                    "cost explorer", "aws budgets",
                    # 11-18 (classifier example #31): three billing/cost subjects with no
                    # keyword drifted to their objects — Cost Optimization Hub -> Compute (ec2),
                    # Split Cost Allocation Data -> Storage (s3), "credit splitting" -> Developer
                    # Tools. Measured: 100-item feed 3 flips (all targets), 1155 historical titles
                    # 3 flips (same), guards with Bedrock/EC2 as subject keep their class.
                    "cost optimization hub", "split cost allocation", "credit splitting"]),
    # Added 09-02. The two prior pins for this family each said, at the time, that a
    # Media category was the right home but too thin to justify (Deadline Cloud at
    # n=1 on 08-22 -> Compute; Elemental/Media* at n=2 on 08-21 -> Networking), and
    # both noted the scattering "will recur". It did, and worse: the two pins live in
    # DIFFERENT categories, so pinning did not stop the split — on 09-02 one feed
    # carried Deadline Cloud (Compute) and MediaTailor (Networking) at once. Across 55
    # daily digests the family is n=5 in 3 categories, MediaTailor alone appearing in
    # two of them. So the trigger both comments pre-registered has fired.
    #
    # Note the deciding factor is the scatter, not the volume: n=5 over 55 days is
    # thin, and by volume alone this would still be the over-fitting refused for new
    # AZs on 08-20. What breaks the tie is that both existing homes were acknowledged
    # as the wrong axis when chosen, and AWS's own console files all of these under
    # Media Services — so this is the "按主体归类" answer rather than a new guess.
    #
    # Measured before changing: exactly 3 flips in the 100-item feed (the 2 Deadline
    # Cloud items + MediaTailor), which is also the full exposure set (3/100 mention
    # any of these keywords), so 0 collateral. Guards checked: MediaConnect -> here,
    # "Direct Connect" stays Networking, "Amazon Connect" stays pinned to 其他, and
    # "Amazon Bedrock now integrates with AWS Elemental MediaConvert" stays AI/ML
    # (the title pass's earliest-keyword rule keeps the subject, not the mention).
    #
    # Deliberately only the service names actually observed: IVS / Elastic Transcoder
    # are absent because adding untested keywords is the speculation refused for
    # "health " on 08-15. Add them when one shows up.
    ("媒体服务", ["elemental", "mediaconnect", "medialive", "mediaconvert",
                  "mediapackage", "mediatailor", "deadline cloud",
                  # 10-28: first IVS item (failover slate) drifted to Management via a
                  # body CloudWatch mention — the "add them when one shows up" case.
                  "amazon ivs"]),
]


def _kw_matches(t: str, kw: str) -> bool:
    return re.search(r"\b" + re.escape(kw.strip()) + r"\b", t) is not None


def _kw_pos(t: str, kw: str) -> int | None:
    m = re.search(r"\b" + re.escape(kw.strip()) + r"\b", t)
    return m.start() if m else None


# Keywords that are real service names but also show up as generic feature words in
# other services' announcements ("VPC support for the Glue connector", "flexible
# batch execution" on Redshift, "via the CLI"). They only decide a category when no
# strong (unambiguous) service keyword matched anywhere.
# Known limitation, found 09-02 while adding 媒体服务 and left alone deliberately:
# because the title pass runs strong-only BEFORE weak, a title whose *subject* is only
# a weak keyword loses to a strong service merely mentioned as its object. "AWS Config
# now supports AWS Elemental MediaLive resource types" files under the MediaLive
# category, not Management. This is structurally the mirror of the bug the nested-loop
# order below was written to fix (there the body hijacked a weak-subject title; here the
# title's own object does). It predates 媒体服务 — the same title went to Networking
# under the old table — so that change altered which wrong category, not whether.
# Left alone until 2026-10-07 because it needed a title with a weak subject AND a strong
# object, which had not occurred in 55 days: the only real instance, "AWS Config now
# supports 15 new resource types" (08-04), names no strong service and filed correctly.
# Acting on a title I invented is the speculation refused for "health " on 08-15.
# FIXED 2026-10-07 when the real one appeared: "AWS Batch now publishes job metrics to
# Amazon CloudWatch" (10-06 17:30) -- weak subject "batch" at position 4 lost to strong
# object "cloudwatch" at 46 and filed under Management. The three earlier Batch items
# (08-25 / 09-17 / 10-05) landed in Compute only because their objects (ECS, EKS) happened
# to be Compute too. Fix is exactly the one predicted here: the TITLE pass now runs a
# single round over strong+weak keywords by position, so the earliest title keyword wins
# regardless of strength; the full-text pass keeps its strong-then-weak order (a body is
# where weak words like "batch"/"model" hijack). Measured over the 100-item feed AND all
# 725 historical digest titles: exactly 1 flip each, both the target, 0 collateral.
# Classifier example #27.
WEAK_KWS = {"vpc", "batch", "support ", " cli", "sdk", "compute ", "config",
            "health ", "model", " q ", "firewall", "artifact ",
            "auto scaling", "generative", "preview"}

# Services with no category of their own. Without a keyword they fall through to the
# description, where whichever service the body happens to name-drop wins — so the same
# service scatters. Amazon Connect is by far the worst case measured: 14 announcements
# across six categories (其他 7, Management 3, AI/ML 2, Storage 1, and an analytics-dashboard
# item into 医疗/生命科学), most recently 08-25 landing in Storage off a passing mention of
# "s3 output files". There is no contact-centre category and 其他 is already where the
# plurality land, so pin them to the fallback rather than inventing a category for one
# service. Measured over the 100-item feed: exactly 1 flip, the target, 0 collateral.
# Services with no category of their own. Left unpinned, each announcement drifts onto
# whatever word its body happens to contain, so the same product lands in several places.
# Amazon Connect earned this the hard way: 14 historical items scattered across 6
# categories (其他 7 / Management 3 / AI/ML 2 / Storage 1 / 医疗·生命科学 1 — a queue
# analytics dashboard filed under healthcare). 其他 is the honest slot, and it was already
# the mode; inventing a "contact centre" category for one product would be worse.
#
# AWS IoT joins on n=1, not n=14: "AWS IoT Core now supports native InfluxDB routing"
# (2026-08-26) went to Database on the word "influxdb". The subject is IoT Core, which has
# no category, so this is the subject-vs-mentioned-technology call — decide by subject. No
# scatter to point at yet, so the rule is doing the work here, not the data; pinning now
# keeps the next IoT item from picking a different category (IoT SiteWise → Analytics on
# "asset model", IoT Device Defender → Security on "defender").
# If IoT items become frequent enough to crowd 其他, add a real category instead.
#
# Amazon SES joins on n=6 with a clear mode: 5 of 6 historical items sit in 其他 (07-21,
# 07-24, 08-06, 08-14 — the last only after narrowing "support " on 08-15 — and 08-21), and
# the 6th, "Amazon SES now supports S/MIME email signing" (09-03), drifted to Security on a
# body mention of "certificate manager". Email has no category; 其他 is the honest slot and
# already the mode. Measured 09-04: exactly 1 flip, the target, 0 collateral; "AWS Config now
# supports Amazon SES resource types" / "Amazon Bedrock now integrates with Amazon SES" keep
# their subjects (position-aware pin).
# AWS Transfer Family joins on n=1 (09-05): "SFTP Connectors now support continuing file
# transfers during credential rotation" drifted to Security on a body mention of "secrets
# manager". AWS files the service under Migration & Transfer, which has no category here;
# Storage was the alternative (it lands files in S3/EFS) but "closest" is not "matching".
# Rule-bearing fix, same as IoT. Exit condition: if Transfer Family items pile up in 其他,
# add a category rather than keep pinning.
# Amazon MQ joins on n=2 (09-11): "Amazon MQ now supports RabbitMQ 4.3" went to Developer
# Tools on a stray " cli" in the body (the same stray word that sent Quick's "deny by default"
# to Developer Tools on 08-20); the only other MQ item on record (07-15, configurable storage
# for RabbitMQ brokers) went to Storage on "storage". Two items, two categories, both wrong.
# AWS files it under Application Integration, which has no category here. Measured on the
# 100-item feed: exactly 1 flip (the target), 0 collateral; " cli" hits 21/100 but is the
# *unique* hit only 1/100 — and that one was this item, so the pin removes its only decisive
# hit. Guards: "Amazon Bedrock now integrates with Amazon MQ" stays AI/ML, "AWS Lambda now
# supports Amazon MQ as an event source" stays Compute, MSK stays Analytics.
# AWS HealthOmics joins on n=5 (09-12): five historical items in four categories (Database on
# "cloudwatch"-adjacent body words 06-17, 其他 08-03 and 09-09, Management 09-12 on the object
# "cloudwatch"; the 08-03 digest that filed one under "医疗 / 生命科学" was hand-written — that
# category never existed in this table, per `git log -S`). No health/life-sciences category
# here; 其他 is already the mode (2/5). Exit condition: if HealthLake / HealthImaging /
# HealthScribe items start appearing too, build a real category instead of pinning four
# services to the fallback.
# AWS Marketplace joins on n=9 (09-12): nine historical items in six categories (其他 4 /
# AI/ML 2 / Management 1 / Compute 1 / 医疗 1) — the widest scatter after Connect. Today's
# "sellers now receive qualified demo and private offer requests in minutes" went to AI/ML on a
# lone body "agentic". Marketplace is a procurement surface, not a service category; 其他 is
# the mode. Guards: "Amazon Bedrock models now available in AWS Marketplace" stays AI/ML
# (position-aware pin), and the two GovCloud/Bedrock-in-Marketplace shapes keep their subject.
# 2026-09-15 (16th case, and a recurrence of the known "same product, two categories" shape):
# "AWS End User Messaging" has zero keyword-table entries (no messag*/sms/whatsapp/pinpoint anywhere),
# so its two announcements the same day split — the WhatsApp one rode a lone body hit on
# `personalize` (pos 787) into AI/ML while the SMS-deliverability one scored nothing and fell to 其他.
# AWS files it under Business Applications / Customer Engagement; no matching category exists here,
# and SES (already pinned) is the same communications family, so pin for consistency. Measured on the
# full 100-item feed: exactly 1 flip (the target), 0 collateral. Guards pass: "Amazon Bedrock now
# integrates with AWS End User Messaging" keeps AI/ML and the AWS Config shape keeps Management via
# the position-aware pin. Exit condition: if 其他 fills up with these, build a real
# "business applications" category instead of pinning further.
# "AWS Service Availability Updates" (09-29 16:21) is a product-lifecycle notice (services
# moving to maintenance / sunset / end of support), not a service: it has no category of
# its own and filed under Compute only because the body lists "Amazon WorkSpaces Secure
# Browser" (WorkSpaces is pinned to Compute). First occurrence, n=1; pinned to the fallback
# by the same rule as Connect/IoT/SES (subject with no matching category -> 其他).
NO_CATEGORY = ["service availability updates",
               "amazon connect", "aws iot", "amazon ses", "aws transfer family", "amazon mq",
               "healthomics", "aws marketplace", "aws end user messaging",
               # "AWS Step Functions adds new AWS service integrations automatically,
               # starting with AWS Lambda MicroVMs" (09-17) went to Compute on the title
               # object "lambda"; the subject has no keyword (W24 had one in AI/ML). AWS
               # files it under Application Integration, like MQ — no category here.
               # Measured 09-17: exactly 1 flip, 0 collateral. Position-aware: "AWS Lambda
               # now integrates with AWS Step Functions" keeps Compute.
               "step functions",
               # "Amazon SNS now supports message payloads up to 1 MiB" (09-18) went to Compute on
               # a body "lambda" at position 895 (same shape as MQ's stray " cli"). AWS files SNS
               # under Application Integration like MQ / Step Functions — no category here.
               # n=1, rule-bearing. Measured 09-19: exactly 1 flip, 0 collateral; "Amazon Bedrock
               # now integrates with Amazon SNS topics" keeps AI/ML, "AWS Lambda now supports
               # Amazon SNS filtering" keeps Compute.
               "amazon sns",
               # "Amazon EventBridge relaunches event buses for enterprise scale" (09-24 21:00,
               # first EventBridge-subject item in the tracker) went to Management on a lone
               # body "cloudformation" at 1628. AWS files EventBridge under Application
               # Integration like MQ / Step Functions / SNS — no category here. n=1,
               # rule-bearing. Measured 09-25: exactly 1 flip, 0 collateral; "AWS Secrets
               # Manager now publishes secret update notifications to Amazon EventBridge"
               # (07-22, the only prior mention) keeps Security via the position rule.
               "eventbridge",
               # "Amazon Braket now in scope for FedRAMP Class C" (10-16 08:00, backfilled 10-18;
               # first Braket item in the tracker) went to Storage on body S3 mentions. AWS
               # files Braket under Quantum Technologies — no category here. n=1, rule-bearing.
               # Measured 10-18: exactly 1 flip, 0 collateral; "Amazon Bedrock now integrates
               # with Amazon Braket" keeps AI/ML via the position rule.
               "amazon braket",
               # "AWS DMS Schema Conversion expands offline source conversion to Oracle"
               # (11-06, backfilled 11-14) went to Networking on a body "direct connect".
               # First DMS item; AWS files DMS under Migration & Transfer like Transfer
               # Family — no category here. n=1, rule-bearing.
               "aws dms", "database migration service"]


def classify(title: str, summary: str) -> str:
    # Prefer matching on the title alone first: the description often name-drops
    # unrelated services (e.g. a Redshift item mentioning "Graviton", or an Aurora
    # DSQL item mentioning "Lambda"), which would otherwise hijack the category.
    t_title = title.lower()
    t_full = (title + " " + summary).lower()
    # A NO_CATEGORY service only wins if it is the *leading* subject of the title, using the
    # same "earliest keyword in the title wins" rule as the title pass below. Short-circuiting
    # instead would misfile announcements that merely mention it: "Amazon Bedrock now
    # integrates with Amazon Connect" is a Bedrock item, and "AWS Config now supports Amazon
    # Connect resource types" is a Config item. Also keeps "AWS Direct Connect" and
    # "MediaConnect" out of it, since those never match "amazon connect".
    pin = min((p for kw in NO_CATEGORY
               if (p := _kw_pos(t_title, kw)) is not None), default=None)
    if pin is not None:
        earliest = None
        for _cat, kws in CATEGORIES:
            for kw in kws:
                p = _kw_pos(t_title, kw)
                if p is not None and (earliest is None or p < earliest):
                    earliest = p
        if earliest is None or pin < earliest:
            return "其他"
    # Title exhausts BOTH its strong and weak keywords before the description gets a
    # vote: with the loops nested the other way, a title whose only keyword is weak
    # ("AWS Config now supports 15 new resource types") loses to a strong service name
    # merely name-dropped in the body ("...across Bedrock, OpenSearch, SageMaker") and
    # a Config item lands in AI/ML.
    # Title: ONE round over strong+weak by position (see the WEAK_KWS note: a weak subject
    # like "AWS Batch" must beat a strong object like "CloudWatch" that comes later in the
    # same title). Full text: strong first, then weak, as before.
    for text, rounds in ((t_title, (False,)), (t_full, (True, False))):
        for strong_only in rounds:
            # In the TITLE passes the earliest-matching keyword wins rather than the
            # first category in CATEGORIES order: AWS titles lead with their subject
            # ("Amazon MSK Express brokers now delivers ... to Amazon S3" is an MSK
            # announcement, not a Storage one), so position tracks the real service
            # while list order just encodes the order this table happens to be in.
            #
            # In the full-text fallback a description name-drops services in arbitrary
            # order, so a single position carries no meaning — but the NUMBER of distinct
            # keywords a category matches does. This used to fall back on CATEGORIES order,
            # which is not evidence at all, only an artifact of how the table was typed, and
            # on 2026-09-01 that threw away a clear signal twice in one feed: "Automated
            # Security Response on AWS adds AI Toolkit" matched inspector/guardduty/macie/
            # security hub (earliest at 371) yet lost to a lone "dynamodb" at 1312 because
            # Database is listed before Security; "AWS Workload Credentials Provider" matched
            # secrets manager/certificate manager/acm yet lost to "ec2". Both differ from the
            # earlier drift cases (WorkSpaces, Clean Rooms, Billing, MWAA, Deadline Cloud):
            # there the body genuinely lacked the right category's keywords, here it had them
            # 3-4 times over. So rank by hit count, then earliest hit, and demote table order
            # to a last resort. Measured over the 100-item feed: exactly 2 flips, both the
            # targets, 0 collateral, with 22 items exposed to the full-text pass.
            #
            # Known bias: categories with longer keyword lists (AI/ML 33, Networking 26,
            # Security 22) can out-count shorter ones (Storage/Database 12) on equally weak
            # evidence. If that starts misfiling things, weight by keyword specificity rather
            # than going back to table order.
            by_position = text is t_title
            best: tuple[int, ...] | None = None
            for idx, (cat, kws) in enumerate(CATEGORIES):
                hits = []
                for kw in kws:
                    if strong_only and kw in WEAK_KWS:
                        continue
                    pos = _kw_pos(text, kw)
                    if pos is not None:
                        hits.append(pos)
                if not hits:
                    continue
                key = ((min(hits), idx) if by_position
                       else (-len(hits), min(hits), idx))
                if best is None or key < best[:-1]:
                    best = (*key, cat)
            if best is not None:
                return best[-1]
    return "其他"


HIGH_KWS = ["generally available", "now available", "ga release", "ga in", "announces ",
            "announces support", "launches ", "introduces ", "new ", "expands to",
            "adds support", "adds ", "now supports", "now support ", "now offers",
            # Compound subjects take a plural verb and modals take the base form, so
            # NEW_CAPABILITY_RE (r"\bnow \w+s\b") misses them: "AWS End User Messaging
            # and Amazon SES now OFFER AI agent skills for the AWS MCP Server" (09-25 07:00)
            # and "Amazon Connect Customer can now IMPORT evaluation form PDFs" graded Low.
            # Fourth recorded impact failure; like #3 it is a missing-verb false negative,
            # but the verb is present and merely inflected. The broad fix (r"\bnow \w+\b")
            # also flips "Amazon EVS now in scope for FedRAMP Class C" Low -> Medium (a
            # compliance-scope item, arguably Low), so two narrow phrases instead, matching
            # the existing "now support " entry. Measured 09-26 over the 100-item feed:
            # exactly 2 flips (both targets), 0 collateral.
            "now offer ", "can now ",
            "preview"]
HIGH_HARD = ["fable", "claude opus", "claude sonnet", "claude haiku",
             "gpt-5", "gpt-6", "bedrock", "sagemaker", "agentcore",
             # Sixth recorded impact failure, and a new mechanism: #1/#2/#5 were REGIONAL_KWS
             # false positives and #3/#4 missing/inflected verbs; this one is the flagship
             # list not knowing a brand-new flagship. "AWS Well-Architected Agent is now
             # available in preview" (10-01 20:00) — a first-party AI agent service billed as
             # the successor to Trusted Advisor and the Well-Architected Tool — graded Medium
             # and the 10-02 digest shipped with zero Top Highlights. Name-pinning is the
             # narrow fix; a generic "announces the preview of" promotion was not measured.
             # Measured 10-02 over the 100-item feed: exactly 1 flip (the target, Medium ->
             # High), 0 collateral.
             "well-architected agent"]


# "X now <verb>s Y" is AWS's standard headline for a new capability. Spelling out
# every verb in HIGH_KWS ("now supports"/"now offers"/...) made the Medium-vs-Low
# call hinge on whether the body text happened to contain a listed phrase — two
# sibling MSK launches on 07-30 split Medium/Low for exactly that reason.
NEW_CAPABILITY_RE = re.compile(r"\bnow \w+s\b")

GA_KWS = ["general availability", "(ga)", " in ga", "generally available"]
# AWS often keeps "GA" out of the headline and states it only in the first line of the
# body ("Today, AWS announces the general availability of vector search for DynamoDB"
# was titled "...now supports real-time vector search" → graded Medium on 08-06).
# Matched as a full phrase, not on "general availability" alone, which also appears in
# unrelated boilerplate; 4/100 feed items hit it, and the regional check above still
# wins first so "<instance> now available in <region>" stays Low.
GA_BODY_RE = re.compile(r"announc\w* the general availability of")
REGIONAL_KWS = ["now available in", "expands to", "additional regions", "govcloud",
                "region is now", "now open", "region expansion", "additional aws region",
                "in the aws ", "new aws region", "local zone"]


NON_REGIONAL_RE = re.compile(
    r"now available in (?:(?:gated|public|limited|private) )?preview"
    r"|now available in the console|now available in aws partner central"
    r"|now available in the sagemaker")


def impact(title: str, summary: str) -> str:
    t_title = title.lower()
    t = (title + " " + summary).lower()
    # "now available in Amazon <product>" is a product/catalog context, never a region: all
    # 8 historical titles of that shape (JumpStart model listings x4, RDS Preview Environment
    # x2, Amazon Quick x1, "The new AgentCore Runtime is now available in Amazon Bedrock
    # AgentCore" 09-18) are non-regional, while every "in AWS ..." title IS a region or
    # partition (GovCloud / European Sovereign Cloud / Europe (Paris)). Without this the
    # next-generation AgentCore Runtime graded Low and missed Top Highlights. Measured
    # 09-19 over the 100-item feed: exactly 1 flip (the target); the JumpStart titles it
    # also frees were already recorded High in the digests, so grading becomes consistent
    # rather than more generous.
    # "in the AWS Management Console" is a product-surface context, not a region: it made
    # "Amazon ECS now provides real-time deployment observability in the AWS Management
    # Console" (09-22) grade Low via REGIONAL_KWS["in the aws "]. Of the 9 historical titles
    # containing "in the AWS ", the other 8 are all Regions / GovCloud / Sovereign Cloud.
    # Measured 09-22 over the 100-item feed: exactly 1 flip (the target, Low -> Medium).
    # "is now available in preview" is a release-stage context, not a region: it made
    # "Amazon Bedrock Managed Agents, powered by OpenAI, is now available in preview"
    # (09-29 21:10) grade Low via REGIONAL_KWS["now available in"] and drop out of Top
    # Highlights — the most main-line-relevant item of that batch (durable sessions, MCP,
    # per-agent IAM role, human approval before consequential actions). Fifth recorded
    # impact failure, same family as #1/#2. Measured 09-30 over the 100-item feed: exactly
    # 1 flip (the target, Low -> High), 0 collateral.
    # Seventh impact failure (12-02, same family): "Amazon Bedrock Gateway and smart routing
    # are now available in gated preview" graded Low. The 09-30 exit condition said: when a
    # further product context shows up, measure a rule instead of adding one more phrase.
    # Measured over all 1,611 historical digest titles: of 218 regional hits, exactly 8 flip
    # under NON_REGIONAL_RE (gated/public preview x3, AWS Partner Central x4, the SageMaker
    # AI Studio x1), all correctly non-regional; the remaining "now available in" titles are
    # all Regions / GovCloud / Sovereign Cloud / "additional regions".
    regional = (any(kw in t_title for kw in REGIONAL_KWS)
                and "now available in amazon " not in t_title
                and "in the aws management console" not in t_title
                and not NON_REGIONAL_RE.search(t_title))
    # Region/partition rollouts are graded Low regardless of the service involved —
    # check this BEFORE the HIGH_HARD promotion, or every "Bedrock now in <region>"
    # and "region expansion of G7e on SageMaker" item claims a Top Highlight slot.
    if regional:
        return "Low"
    # The flagship-service promotion keys off the TITLE only. Matched on full text, a
    # description that merely name-drops one ("...from notebooks in Amazon SageMaker
    # Unified Studio" on an EMR Spark Connect item) promoted unrelated announcements
    # to High and pushed them into Top Highlights.
    if any(_kw_matches(t_title, kw) for kw in HIGH_HARD) and any(kw in t for kw in HIGH_KWS):
        return "High"
    # GA of a service/capability is High (region rollouts already returned above).
    if any(kw in t_title for kw in GA_KWS) or GA_BODY_RE.search(summary.lower()):
        return "High"
    # Low signals are matched on the TITLE only: a long description almost always
    # contains the word "documentation" (the "see the docs" boilerplate), which
    # would otherwise force every verbose announcement down to Low.
    if any(kw in t_title for kw in ["update to", "documentation", "now supports french",
                                    "now supports japanese", "now supports german",
                                    "available in price", "minor"]):
        return "Low"
    if any(kw in t for kw in HIGH_KWS) or NEW_CAPABILITY_RE.search(t_title):
        return "Medium"
    # A flagship service leading a non-regional headline that carries none of the usual
    # verbs is still a capability, not a footnote: "Amazon SageMaker HyperPod Inference
    # Gateway for scalable LLM inference" (09-24 08:00) is a new gateway component and
    # graded Low because AWS wrote it as a noun phrase ("X for Y"). Third recorded impact
    # failure; unlike #1/#2 (REGIONAL_KWS false positives) this one is a missing verb.
    # Checked AFTER the Low-signal title words above so "minor"/"documentation" items on
    # flagship services stay Low. Measured 09-25 over the 100-item feed: exactly 1 flip
    # (the target, Low -> Medium), 0 collateral.
    if any(_kw_matches(t_title, kw) for kw in HIGH_HARD):
        return "Medium"
    return "Low"


# Sections this script generates. Anything else in an existing same-date file is
# hand-written (小结与趋势 / Open Questions / Sources ...) and must survive a re-run:
# the file is written once per calendar date, but cron fires at 09:04 while manual
# catch-up runs happen earlier, so a re-run used to silently wipe the prose.
GENERATED_SECTIONS = {"Top Highlights", "按类别详情"}

# Matches the table rows this script emits, so a re-run can recover what an earlier
# run on the same date already listed. Needed because the 24h window slides: re-running
# at 09:04 after a 02:30 run drops every item published before 09:04 the previous day,
# which would silently shrink the day's digest.
# The optional "ᴮ" is the backfill marker (see BACKFILL_HOURS); it also appeared as a
# hand-written annotation in the 08-01..08-03 catch-up digests.
ROW_RE = re.compile(
    r"^\|\s*(\d{2})-(\d{2}) (\d{2}):(\d{2})\s*(ᴮ)?\s*\|\s*\[(.+?)\]\((\S+?)\)\s*\|\s*(\w+)\s*\|\s*$"
)

# 2026-08-14: the feed DOES backfill — items appear carrying timestamps hours to days in
# the past. Proven on 08-12: at 08-13 09:10 both the RSS and the dirs API reported 6 items
# for 08-12 (first at 17:09); a day later both reported 9 (first at 14:34). The three
# late arrivals sat *inside* the window the 08-13 run had already covered.
#
# Combined with a fixed 24h lookback that made the loss permanent AND silent: by the time
# such an item shows up, the only run whose window covered it has already happened, and
# every later run's window has slid past it. Reconciling 07-31..08-13 against the dirs API
# found 25 of 149 announcements (16.8%) that never reached any digest this way.
# So look back further than a day and re-admit anything the recent digests never listed.
# This cannot double-list: items already in a recent digest are filtered out by link.
#
# 96 -> 168 on 2026-08-21, and the deciding argument is about measurement, not safety.
# By then backfill-delays.tsv held 12 valid rows / 8 distinct events, with upper bounds
# 88.3, 86.5, 42.1, 42.1, 34.9, 31.4, 29.1, 25.1. Two of eight events sit 8-10h under the
# 96h ceiling, and they come from unrelated services (Amazon Quick, Amazon Location),
# so the 88.3h reading is not the one-off it looked like on 08-18.
#
# The censoring is the real point: an upper bound is `now - pubDate`, so a delay longer
# than the window is not merely unmeasured, it is *invisible* — the item never enters the
# window at all. A cluster pressed right against the ceiling is exactly the shape a
# truncated distribution makes. Widening therefore does two jobs: it recovers items in the
# 96-168h band, and it tests whether that band is populated. If nothing above 88h ever
# shows up, 96 was in fact adequate and this can go back down with evidence.
#
# 168 -> 216 on 2026-09-17. The (96,168] band did fill (five times by 09-16), and the
# quantity that matters is not the window but `window - run interval`: at daily runs a
# 168h window only *guarantees* delays <= 144h; anything longer is recovered only if a
# run happens to align. Two of 84 valid delay points (2%) exceeded 144h — CloudFormation
# contract tests v2 at 161.7h (09-09, Labor-Day week, then explained as holiday backlog)
# and AWS PCS GRES/MIG at 145.1h (09-17, an ordinary week, pubDate 09-11 08:00). The
# second point removes the holiday explanation, and it sat 22.9h from being invisible.
# 216 (9 days) is chosen, not 240, because the over-window loss check below is blind
# when the feed is shallower than BACKFILL_HOURS, and the shallowest feed observed is
# 241.6h (09-11): 216 keeps that check live on the busiest week seen while guaranteeing
# 192h > 161.7h max. Zero of the 84 points exceed 192h.
#
# 216 -> 240 on 2026-10-21, on the exit condition written then ("one more point >168h").
# AgentCore Memory long-term TTL (pubDate 10-13 16:00, ordinary week) logged 161.1-185.1h:
# its lower bound alone is past 168's 144h guarantee, so under 168 it was lost for certain,
# and its upper bound sits 6.9h under 216's 192h guarantee. 240 guarantees 216h. The cost
# is the one weighed on 09-17: the loss check below goes blind whenever the feed is
# shallower than 240h (minimum seen 218.1h on 10-03). That blindness is announced on
# stderr and in window-health.tsv; a loss past the guarantee would not be. 206 valid
# points then: >144h 5, >168h 1, >192h 0.
BACKFILL_HOURS = 240
# How many recent digests to read when deciding "have I already covered this?".
# Must span more calendar days than BACKFILL_HOURS, or a re-admitted item could fall off
# the far end of the scan and be reported twice. At one digest per day, 12 files covers
# ~12 days against a 7-day window; 8 files (~8 days) was only barely enough for 96h and
# would have been too tight here. 12 -> 14 with the 216h (9-day) window on 2026-09-17.
BACKFILL_SCAN_FILES = 14
# First run that applied BACKFILL_HOURS. Runs before this only looked back 24h, so the
# absence they prove is narrower. Recorded as a date because the mechanism landed with a
# code change, not with data we can sniff: a backfill-capable run that finds nothing looks
# identical in its digest to a pre-backfill run.
BACKFILL_SINCE = dt.datetime(2026, 8, 15, tzinfo=dt.timezone.utc)
# Lookback each past run actually had, as (first run using it, hours). The lower bound in
# _log_backfill_delays asks "did run r's window contain pubDate?" and must use r's own
# window, not today's: crediting a 2026-09 run with a 240h window would claim an absence
# it never observed. Change times are the commits that changed BACKFILL_HOURS (a same-day
# run just before a commit is assigned the older, narrower window — the safe direction).
LOOKBACK_HISTORY = [
    (BACKFILL_SINCE, 96),
    (dt.datetime(2026, 8, 21, 4, 59, tzinfo=dt.timezone.utc), 168),
    (dt.datetime(2026, 9, 17, 9, 10, tzinfo=dt.timezone.utc), 216),
    (dt.datetime(2026, 10, 21, 9, 30, tzinfo=dt.timezone.utc), 240),
]


def _lookback_at(t: dt.datetime) -> int:
    look = 24
    for since, hours in LOOKBACK_HISTORY:
        if t >= since:
            look = hours
    return look
# Any aws.amazon.com link in a digest counts as covered, not just generated table rows —
# hand-written prose links to announcements too (the 08-01..08-03 catch-up did exactly that).
ANY_LINK_RE = re.compile(r"\]\((https://aws\.amazon\.com[^)\s]*)\)")

# The feed serves the same announcement under two URL forms — with and without the
# /about-aws/ prefix — and every link comparison here was a raw string match, so one
# announcement counted as two. 2026-08-20 audit: three Amazon Quick items were reported
# twice (08-13/08-14 as `/whats-new/...`, again on 08-18 as `/about-aws/whats-new/...`),
# and because the second sighting looked like a late arrival it also wrote three bogus
# rows to backfill-delays.tsv claiming 60-82h delays. Those were the points that made 96h
# look nearly exhausted; only one of that batch was ever real.
#
# Deliberately narrow: strip the prefix and trailing slash, keep `whats-new/YYYY/MM/slug`.
# Collapsing to the slug alone was measured over every digest to date and merged 3 pairs
# of *different* announcements, because AWS also publishes bare service-name URLs
# (.../2026/08/amazon-quick/, .../amazon-connect/, and today .../amazon-sagemaker/).
# Prefix-only: 3 correct merges, 0 false merges.
def _canon_link(u: str) -> str:
    return re.sub(r"^https://aws\.amazon\.com/about-aws/",
                  "https://aws.amazon.com/", u.strip()).rstrip("/").lower()


# Printing each observation would not accumulate them — this runs from cron, whose stdout
# is not kept — so append them to a file instead. These rows are what turned BACKFILL_HOURS
# from a guess into a decision (see the 96 -> 168 note above); keep feeding them, and read
# the *upper-bound* distribution rather than any single value. Rows marked "# INVALID" are
# kept on purpose: they were the evidence behind an earlier, wrong reading of the margin.
DELAY_LOG = OUT_DIR / "backfill-delays.tsv"
RUN_TS_RE = re.compile(r"^- \*\*抓取时间:\*\*\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) UTC")

# 2026-08-27: the two window questions below had been answered by hand-running a snippet
# after each digest — seven times. That makes the measurement depend on my remembering it,
# which is the same silent-failure shape MAX_RSS_AGE_MIN exists to remove, only with me as
# the component that quietly stops working. Written to a file, not just stderr, for the
# reason DELAY_LOG exists: this runs from cron and stderr is not retained.
WINDOW_LOG = OUT_DIR / "window-health.tsv"
# Lower edge of the band that widening 96 -> 168 was supposed to recover. Populated band =>
# the widening earns its keep;永久空 => 96 was adequate and 168 can come back down.
WIDEN_FROM_HOURS = 96


def _feed_pairs(items) -> list[tuple[dt.datetime, str]]:
    """(pubDate, link) for every feed item, parsed exactly as the main loop does.

    Same rules on purpose: a checker that is looser than the thing it checks invents
    problems (or hides them) — this repo has burned a whole afternoon on that twice.
    """
    out = []
    for it in items:
        link = (it.findtext("link") or "").strip()
        try:
            pub = parsedate_to_datetime((it.findtext("pubDate") or "").strip())
        except Exception:
            continue
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=dt.timezone.utc)
        out.append((pub, link))
    return out


def _log_window_health(items, now_utc, covered, reported) -> tuple[int, int]:
    """Record whether the backfill window is still wide enough, and return the two counts.

    CLAUDE.md reasons that an over-window item is structurally invisible: it cannot enter
    the window, so its loss cannot be observed. That holds only while feed depth <= window.
    The feed currently carries ~300h against a 168h window, so the over-window band is
    directly checkable — an uncovered item there is an announcement being permanently lost
    right now, which is the one failure this whole backfill mechanism exists to prevent.

    `covered` and `reported` must hold _canon_link() output, matching _already_covered()'s
    contract; passing raw URLs silently defeats the /about-aws/ merge and over-reports loss.
    `covered` must also reach at least as far back as the feed does (_all_digest_links());
    a 12-file set went stale on 2026-09-16 when feed depth passed 12 days and produced a
    false loss alert. The check is blind below BACKFILL_HOURS (said aloud below) and was
    falsely loud above the covered set's reach — two ends, two failure modes.
    """
    ages = []
    for pub, link in items:
        age = (now_utc - pub).total_seconds() / 3600
        ages.append((age, _canon_link(link)))
    if not ages:
        return 0, 0
    span = max(a for a, _ in ages)

    def uncovered(lo, hi):
        band = [(a, c) for a, c in ages if lo < a <= hi]
        return band, [c for a, c in band if c not in covered and c not in reported]

    widen_band, widen_unc = uncovered(WIDEN_FROM_HOURS, BACKFILL_HOURS)
    over_band, over_unc = uncovered(BACKFILL_HOURS, span)

    if over_unc:
        # Hard, loud, and specific: this is real loss, not a margin question.
        print(f"  !! {len(over_unc)} announcement(s) older than BACKFILL_HOURS="
              f"{BACKFILL_HOURS} are in the feed but in no digest — being permanently "
              f"lost. Raise BACKFILL_HOURS (feed carries {span:.0f}h).", file=sys.stderr)
        for c in over_unc[:10]:
            print(f"       {c}", file=sys.stderr)
    if span <= BACKFILL_HOURS:
        # The check just went blind; say so rather than reporting a reassuring zero.
        print(f"  ! feed depth {span:.0f}h <= BACKFILL_HOURS {BACKFILL_HOURS}: "
              f"over-window loss is not observable this run", file=sys.stderr)

    # Append-only + a same-minute re-run would double-count. DELAY_LOG got an equivalent
    # guard (`already_reported`); this log was added later and inherited the same hole.
    # Key on run_utc only, deliberately narrowly: a re-run in the *same minute* yields a
    # byte-identical row (span is rounded to 0.1h = 6 min), so skipping loses nothing,
    # while a later run in the same day is a genuinely new feed_span_h reading and must
    # still be recorded — CLAUDE.md wants that column's *minimum* watched, so readings are
    # the asset. Only the append is skipped: the counts and the stderr alarms above still
    # fire, because a second run must still shout if announcements are being lost.
    stamp = f"{now_utc:%Y-%m-%d %H:%M}"
    new = not WINDOW_LOG.exists()
    if not new:
        existing = {ln.split("\t", 1)[0]
                    for ln in WINDOW_LOG.read_text(encoding="utf-8").splitlines()[1:]}
        if stamp in existing:
            return len(widen_unc), len(over_unc)
    with WINDOW_LOG.open("a", encoding="utf-8") as fh:
        if new:
            fh.write("run_utc\tfeed_span_h\tbackfill_hours\twiden_band_items\t"
                     "widen_band_uncovered\tover_window_items\tover_window_uncovered\n")
        fh.write(f"{stamp}\t{span:.1f}\t{BACKFILL_HOURS}\t"
                 f"{len(widen_band)}\t{len(widen_unc)}\t"
                 f"{len(over_band)}\t{len(over_unc)}\n")
    return len(widen_unc), len(over_unc)


def _prior_run_times() -> list[dt.datetime]:
    """Fetch timestamps from past digest headers, newest first.

    Merge-write overwrites the header, so this sees only each day's *last* run — which is
    the conservative direction for the bound below (a later run is a tighter one).
    """
    out: list[dt.datetime] = []
    for p in sorted(OUT_DIR.glob("????-??-??.md"), reverse=True):
        for line in p.read_text(encoding="utf-8").splitlines()[:8]:
            m = RUN_TS_RE.match(line)
            if m:
                out.append(dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                           .replace(tzinfo=dt.timezone.utc))
                break
    return sorted(out, reverse=True)


def _log_backfill_delays(rows: list[dict], now_utc: dt.datetime,
                         already_reported: set[str] | None = None) -> int:
    """Record how late the feed produced each backfilled item. Returns points written.

    `already_reported` are links an *earlier run of the same day* already listed. They must
    be excluded: `_already_covered()` skips today's own digest on purpose (fresh RSS should
    win on classification), so a second run re-detects the same items as backfill. Without
    this, 2026-08-18 wrote each of four items twice — and the duplicate's lower bound cited
    the 07:18 run as proof of absence even though 07:18 is the run that reported it, pushing
    the bound from a true ~60h to ~88h. One backfill event must produce one point: CLAUDE.md
    already notes these have to be aggregated per event before any distribution analysis,
    and silent duplicates would double-weight whichever events happen to span two runs.

    Reported as an interval, because a single number would overstate what is known:
      * upper = now - pubDate. This run is merely the first to *report* the item; it may
        have entered the feed any time earlier and simply been missed.
      * lower = r - pubDate, where r is the latest prior run whose *effective lookback*
        contained pubDate and which still did not list the item ⟹ at r it was
        demonstrably absent. Effective lookback is per-run, because it changed:
        runs before BACKFILL_SINCE only looked back 24h, later runs used whatever
        BACKFILL_HOURS was at the time (LOOKBACK_HISTORY). Using a flat 24h (as this did originally) throws away provable
        absence: 2026-08-18 logged four items whose 96h-window runs on 08-16 and 08-17
        found nothing, so their lower bound is ~60h, not the ~12h a 24h window yields.
        That matters because these points exist to decide whether BACKFILL_HOURS can be
        lowered — a too-small lower bound would make the window look safer than it is.
        Empty when no such run exists — the delay then has no lower bound from this data.
    """
    seen = already_reported or set()
    bf = [r for r in rows if r.get("backfill") and _canon_link(r["link"]) not in seen]
    if not bf:
        return 0
    runs = _prior_run_times()
    fresh = not DELAY_LOG.exists()
    with DELAY_LOG.open("a", encoding="utf-8") as f:
        if fresh:
            f.write("observed_utc\tpub_utc\tdelay_lower_h\tdelay_upper_h\tlink\n")
        for r in sorted(bf, key=lambda r: r["pub"]):
            pub = r["pub"]
            lower = ""
            # dirs-only item: it was never in the RSS feed, so an RSS run "missing" it
            # proves nothing about when it became available upstream -> no lower bound.
            dirs_src = r.get("dirs_only", False)
            for t in runs:  # newest first ⟹ first match is the item's last missed chance
                # Skip this very run: its header may already be on disk (same-day merge
                # write, or a re-run), and it is the run *reporting* the item, so it
                # proves nothing about absence. Widening the window to BACKFILL_HOURS
                # exposed this — under a flat 24h it could never match an older pubDate.
                if t >= now_utc:
                    continue
                look = _lookback_at(t)
                if t >= pub >= t - dt.timedelta(hours=look):
                    if not dirs_src:
                        lower = f"{(t - pub).total_seconds() / 3600:.1f}"
                    break
            f.write(f"{now_utc:%Y-%m-%d %H:%M}\t{pub:%Y-%m-%d %H:%M}\t{lower}\t"
                    f"{(now_utc - pub).total_seconds() / 3600:.1f}\t{r['link']}\n")
    return len(bf)


def _recent_digests(out_path: Path) -> list[Path]:
    """The BACKFILL_SCAN_FILES most recent digests *other than* the one being written.

    Excluding out_path before slicing is the whole point: slicing first and skipping
    afterwards silently drops a day of coverage on the second run of any day, because
    today's file is then counted toward the quota and then thrown away. That off-by-one-day
    made _log_window_health() print a false "being permanently lost" alert for 5 items on
    2026-08-31's second run -- all 5 sat in the digest that had just fallen off the far end.
    A hard alert that fires falsely trains you to ignore it, so this is worse than a missing
    check. Same family as _prior_run_times() and the out_path construction bug: reusing a
    helper inherits its assumption about *when* it is called.
    """
    files = sorted(OUT_DIR.glob("????-??-??.md"), reverse=True)
    return [p for p in files if p != out_path][:BACKFILL_SCAN_FILES]


def _all_digest_links(out_path: Path) -> set[str]:
    """Canonical links from *every* digest other than out_path.

    For the over-window loss check only. That check reaches back to the feed's depth, not
    to BACKFILL_HOURS, and feed depth is not bounded by anything I control: on 2026-09-16
    it hit 327h (13.6 days) while _recent_digests() read 12 files, so the 09-03 digest had
    just fallen off the far end and a 09-02 announcement it listed was reported as "being
    permanently lost". Third false positive from this alarm (08-31 twice, off-by-one). A
    covered set whose reach is shorter than the band it is asked about produces exactly
    this: the alarm is valid only while feed_span_h <= scan reach, and feed_span_h is the
    quantity we already know drifts. Reading every digest costs milliseconds and removes
    the coupling. _already_covered() keeps its 12-file window on purpose (its band is the
    168h backfill window, which 12 daily files comfortably span).
    """
    covered: set[str] = set()
    for p in sorted(OUT_DIR.glob("????-??-??.md")):
        if p == out_path:
            continue
        covered.update(_canon_link(u)
                       for u in ANY_LINK_RE.findall(p.read_text(encoding="utf-8")))
    return covered


def _already_covered(out_path: Path) -> set[str]:
    """Canonical links listed by any recent digest, so backfill is only reported once."""
    covered: set[str] = set()
    for p in _recent_digests(out_path):
        covered.update(_canon_link(u)
                       for u in ANY_LINK_RE.findall(p.read_text(encoding="utf-8")))
    return covered


# Title -> canonical link, from the same recent digests. Canonicalising links fixes the
# /about-aws/ split but cannot catch a re-publication whose *slug* also changed: "Amazon
# Quick adds deny by default for custom permissions" ran 08-12 as
# `amazon-quick-deny-by-default-permissions` and again 08-19 as `amazon-quick-deny-by-default`.
# Flagged rather than dropped: AWS reuses headlines for successive regional rollouts, so
# an exact-title match is evidence for a human to check, not grounds for suppression.
# Measured over every digest to date: 5 exact-title/different-URL pairs, all genuine
# duplicates, so the flag is quiet enough to be worth printing.
def _prior_titles(out_path: Path) -> dict[str, str]:
    ROW_LINK = re.compile(r"^\|.*?\[([^\]]+)\]\((https://aws\.amazon\.com[^)\s]*)\)")
    seen: dict[str, str] = {}
    for p in _recent_digests(out_path):
        for line in p.read_text(encoding="utf-8").splitlines():
            m = ROW_LINK.match(line)
            if m:
                seen.setdefault(m.group(1).strip().replace("\\|", "|"),
                                _canon_link(m.group(2)))
    return seen


# (pubDate "MM-DD HH:MM", title) -> canonical link, from the same recent digests.
#
# 2026-09-10: a third URL-variant shape, and the first one _canon_link() cannot reach.
# "Dynamic Image Transformation for Amazon CloudFront adds four new features" was published
# 09-08 14:32 under the slug `dynamic-image-transfromation-…` (typo) and listed in the 09-09
# digest. By 09-10 the feed carried the same item, same pubDate to the minute, under the
# corrected slug `…-transformation-…`; the old URL now 301s to the new one. The link-based
# `covered` set therefore missed it, it was re-listed as a backfill, and a bogus 18.6/42.5h
# row went into backfill-delays.tsv. So: AWS *does* fix slugs after publication — the
# "错填固化" observation of 08-29 held for the year/month path segment, not for the slug.
#
# Why this is a drop and not just a flag, unlike _prior_titles: the title-only match is
# noisy by design (AWS reuses headlines for regional rollouts and the monthly RDS CU/GDR
# notices — 6 title-only groups over all digests, 5 of them distinct announcements).
# Requiring the pubDate to match to the minute as well makes it precise: measured over
# every digest row to date, exactly one (time, title) pair maps to two links, and it is
# this typo fix. A re-issue gets a fresh pubDate; a corrected slug keeps the old one.
def _prior_title_times(out_path: Path) -> dict[tuple[str, str], str]:
    ROW_TT = re.compile(
        r"^\|\s*(\d{2}-\d{2} \d{2}:\d{2})\s*ᴮ?\s*\|\s*\[([^\]]+)\]\((https://aws\.amazon\.com[^)\s]*)\)")
    seen: dict[tuple[str, str], str] = {}
    for p in _recent_digests(out_path):
        for line in p.read_text(encoding="utf-8").splitlines():
            m = ROW_TT.match(line)
            if m:
                seen.setdefault((m.group(1), m.group(2).strip().replace("\\|", "|")),
                                _canon_link(m.group(3)))
    return seen


def _slug_corrected(prior_tt: dict[tuple[str, str], str], pub: dt.datetime,
                    title: str, link: str) -> str | None:
    """Return the previously listed canonical link if this item is the same announcement
    (same title, same pubDate to the minute) re-published under a different slug; else None.
    Same link is not a correction — that is the ordinary window-overlap case."""
    prev = prior_tt.get((pub.strftime("%m-%d %H:%M"), title))
    if prev is not None and prev != _canon_link(link):
        return prev
    return None


def _parse_existing(path: Path) -> tuple[dict[str, dict], list[str]]:
    """Return (rows-by-link, hand-written-prose-lines) from a previous same-date run."""
    if not path.exists():
        return {}, []
    text = path.read_text(encoding="utf-8")
    today = dt.datetime.now()

    prior: dict[str, dict] = {}
    prose: list[str] = []
    current = None  # current "## " section title
    cat = None      # current "### <Category> (n 项)" subsection — this is the category
    for line in text.splitlines():
        if line.startswith("## ") and not line.startswith("### "):
            current = line[3:].strip()
            cat = None
            if current not in GENERATED_SECTIONS:
                prose.append(line)
            continue
        if current is not None and current not in GENERATED_SECTIONS:
            prose.append(line)
            continue
        if line.startswith("### "):
            # Strip the " (n 项)" suffix; the category name is what precedes it.
            cat = re.sub(r"\s*\(\d+\s*项\)\s*$", "", line[4:]).strip()
            continue
        m = ROW_RE.match(line)
        if not m:
            continue
        mon, day, hh, mm, bmark, title, link, imp = m.groups()
        # Rows carry only MM-DD; pick the year that puts them at or before today.
        year = today.year
        try:
            pub = dt.datetime(year, int(mon), int(day), int(hh), int(mm),
                              tzinfo=dt.timezone.utc)
        except ValueError:
            continue
        if pub.date() > today.date():
            pub = pub.replace(year=year - 1)
        prior[link] = {"title": title.replace("\\|", "|"), "link": link, "pub": pub,
                       "descr": "", "category": cat or "其他", "impact": imp,
                       # 2026-11-21: keep the ᴮ mark on carry — it was dropped, so a
                       # same-day rerun silently turned backfilled rows into in-window ones.
                       "backfill": bool(bmark), "carried": True}
    while prose and not prose[-1].strip():
        prose.pop()
    return prior, prose


MAX_RSS_AGE_MIN = 60


# 2026-11-21: second backfill source. On 11-19 and again on 11-21 the RSS feed (100
# items) was shallower than the backfill delay — re:Invent-week volume put its span at
# 73h then 40h — so late-arriving announcements were never in ANY RSS snapshot and both
# the backfill path and the over-window detector were blind to them (6 found by hand in
# dirs pages). The exit condition written on 11-19 ("dirs reconciliation nonzero again
# -> wire dirs in") fired today. dirs pages are optional: missing/stale files only warn,
# because the RSS path must keep working on its own.
DIRS_GLOB = "/tmp/aws-dirs-p*.json"
DIRS_FETCH = ('for p in 0 1 2; do curl -s -G "https://aws.amazon.com/api/dirs/items/search" '
              '--data-urlencode "item.directoryId=whats-new-v2" '
              '--data-urlencode "sort_by=item.additionalFields.postDateTime" '
              '--data-urlencode "sort_order=desc" --data-urlencode "size=100" '
              '--data-urlencode "page=$p" --data-urlencode "item.locale=en_US" '
              '-A "Mozilla/5.0" -o /tmp/aws-dirs-p$p.json; done')


def _dirs_entries() -> list[tuple[str, str, dt.datetime, str]]:
    import glob, json
    out = []
    files = sorted(glob.glob(DIRS_GLOB))
    if not files:
        print(f"  ~ no dirs pages at {DIRS_GLOB}; RSS-only backfill this run\n    {DIRS_FETCH}",
              file=sys.stderr)
        return out
    for f in files:
        age_min = (dt.datetime.now().timestamp() - Path(f).stat().st_mtime) / 60
        if age_min > MAX_RSS_AGE_MIN:
            print(f"  ~ {f} is {age_min:.0f} min old; ignored", file=sys.stderr)
            continue
        try:
            data = json.load(open(f))
        except Exception as e:
            print(f"  ~ {f} unreadable ({e}); ignored", file=sys.stderr)
            continue
        for it in data.get("items", []):
            a = it.get("item", {}).get("additionalFields", {})
            url = (a.get("headlineUrl") or "").strip()
            if url.startswith("/"):
                url = "https://aws.amazon.com" + url
            try:
                pub = dt.datetime.fromisoformat(a["postDateTime"].replace("Z", "+00:00"))
            except Exception:
                continue
            if url and a.get("headline"):
                out.append((a["headline"].strip(), url, pub, a.get("postBody") or ""))
    return out


def main() -> int:
    if not RSS.exists():
        print("RSS missing", file=sys.stderr)
        return 1
    # 2026-08-14: caught a silent false zero. The wrapper had curl'd the feed to a
    # different path, so this read a day-old /tmp/aws-rss.xml and reported "0 items"
    # — which on a quiet weekday morning is entirely plausible and would have been
    # written up as a real publishing gap. Fail loudly instead: a stale feed is
    # indistinguishable from a quiet day in the output, so it must not be silent.
    age_min = (dt.datetime.now().timestamp() - RSS.stat().st_mtime) / 60
    if age_min > MAX_RSS_AGE_MIN:
        print(f"RSS at {RSS} is {age_min:.0f} min old (limit {MAX_RSS_AGE_MIN}). "
              f"Re-fetch it before running:\n"
              f'  curl -s "https://aws.amazon.com/about-aws/whats-new/recent/feed/" -o {RSS}',
              file=sys.stderr)
        return 2
    tree = ET.parse(RSS)
    root = tree.getroot()
    items = root.findall(".//item")
    now_utc = dt.datetime.now(dt.timezone.utc)
    cutoff = now_utc - dt.timedelta(hours=24)
    backfill_cutoff = now_utc - dt.timedelta(hours=BACKFILL_HOURS)
    covered = _already_covered(OUT_DIR / dt.datetime.now().strftime("%Y-%m-%d.md"))
    prior_tt = _prior_title_times(OUT_DIR / dt.datetime.now().strftime("%Y-%m-%d.md"))
    slug_fixed: list[tuple[str, str, str]] = []   # (title, new canon link, old canon link)
    rows = []
    backfilled = 0
    seen_links = set()
    entries = []
    for it in items:
        try:
            pub = parsedate_to_datetime((it.findtext("pubDate") or "").strip())
        except Exception:
            continue
        entries.append(((it.findtext("title") or "").strip(),
                        (it.findtext("link") or "").strip(), pub,
                        (it.findtext("description") or "").strip()))
    # RSS first, so on any overlap the RSS copy wins via seen_links below.
    dirs_entries = _dirs_entries()
    dirs_only = 0
    rss_links = {_canon_link(e[1]) for e in entries}
    dirs_links: set[str] = set()
    for e in dirs_entries:
        if _canon_link(e[1]) not in rss_links:
            entries.append(e)
            dirs_links.add(_canon_link(e[1]))
            dirs_only += 1
    for title, link, pub, descr_raw in entries:
        descr = html.unescape(re.sub(r"<[^>]+>", " ", descr_raw))
        descr = re.sub(r"\s+", " ", descr).strip()
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=dt.timezone.utc)
        prev = _slug_corrected(prior_tt, pub, title, link)
        if prev is not None:
            # Same announcement under a corrected slug: already reported, must not be
            # re-listed, must not be logged as a backfill delay. See _prior_title_times.
            slug_fixed.append((title, _canon_link(link), prev))
            continue
        is_backfill = False
        if pub < cutoff:
            # Older than the normal window: keep it only if it never made it into a
            # recent digest, i.e. it arrived after the run that should have caught it.
            if pub < backfill_cutoff or _canon_link(link) in covered:
                continue
            is_backfill = True
        if _canon_link(link) in seen_links:
            continue
        seen_links.add(_canon_link(link))
        if is_backfill:
            backfilled += 1
        rows.append({
            "title": title,
            "link": link,
            "pub": pub,
            "descr": descr,
            "category": classify(title, descr),
            "impact": impact(title, descr),
            "backfill": is_backfill,
            "dirs_only": _canon_link(link) in dirs_links,
        })
    today = dt.datetime.now().strftime("%Y-%m-%d")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{today}.md"

    # Merge with whatever an earlier run today already wrote, so neither the prose nor
    # items that have since slid out of the 24h window are lost. Fresh RSS wins on
    # conflict — the classifier/impact heuristics may have been fixed since.
    prior, prose = _parse_existing(out)
    fresh_links = {_canon_link(r["link"]) for r in rows}
    carried = [r for link, r in prior.items() if _canon_link(link) not in fresh_links]
    rows += carried
    rows.sort(key=lambda r: r["pub"], reverse=True)
    logged = _log_backfill_delays(rows, now_utc,
                                 already_reported={_canon_link(l) for l in prior})

    # Deliberately after `prior` is parsed: `covered` skips today's own digest so fresh RSS
    # can win on classification, which would make an earlier same-day run's items look
    # uncovered and false-alarm on the second daily run. Items reported right now are not
    # losses either, hence `rows` counts as reported too.
    # A corrected slug is covered under its old link; count the new link as covered too, or
    # the over-window check would report the same announcement as being lost.
    # `covered` reads 12 files (enough for the 168h backfill band); the loss check below
    # reaches the whole feed depth (327h on 09-16), so it needs every digest — see
    # _all_digest_links().
    _log_window_health(_feed_pairs(items), now_utc,
                       _all_digest_links(out) | {new for _, new, _ in slug_fixed},
                       {_canon_link(l) for l in prior} | fresh_links)
    for title, new, old_link in slug_fixed:
        print(f"  ! 同标题、同 pubDate、不同链接 → 判为发布后修正的 slug，已跳过（不重列、不记延迟）:"
              f"\n      {title}\n      now : {new}\n      prev: {old_link}", file=sys.stderr)

    # Same headline as a recent digest under a different canonical link — see _prior_titles.
    prior_titles = _prior_titles(out)
    repeats = [r for r in rows
               if r["title"] in prior_titles
               and prior_titles[r["title"]] != _canon_link(r["link"])]
    for r in repeats:
        print(f"  ! 标题与最近 digest 重复但链接不同（可能是换 slug 重发，请人工确认）:"
              f"\n      {r['title']}\n      now : {_canon_link(r['link'])}"
              f"\n      prev: {prior_titles[r['title']]}", file=sys.stderr)

    carried_bf = sum(1 for r in carried if r.get("backfill"))
    all_bf = backfilled + carried_bf
    lines = [f"# AWS What's New: {today}", "",
             f"- **抓取时间:** {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
             f"- **过去 24h 公告数:** {len(rows) - all_bf}"
             + (f"（本次抓取 {len(fresh_links) - backfilled} + 早前同日抓取保留 {len(carried) - carried_bf}）"
                if len(carried) > carried_bf else "")
             + (f" ＋ **补录 {all_bf} 条**（`ᴮ`，pubDate 早于 24h 窗口但从未进过任何 digest）"
                if all_bf else ""),
             "- **Source:** https://aws.amazon.com/about-aws/whats-new/recent/feed/",
             ""]
    if not rows:
        lines += ["", "过去 24h RSS 无新条目。", ""]
        # Preserve hand-written sections here too. The zero-item path used to return
        # early without appending `prose`, so a later same-day run (e.g. the 09:04
        # cron after a manual morning run) silently wiped analysis written into a
        # weekend/empty digest. Weekend digests are exactly where the prose is the
        # only content, so losing it defeated the whole point of merge-write.
        if prose:
            lines += prose + [""]
        out.write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote {out} (0 items, {len(prose)} prose lines kept)")
        return 0

    highs = [r for r in rows if r["impact"] == "High"][:5]
    if highs:
        lines += ["## Top Highlights", ""]
        for r in highs:
            lines.append(f"- [{r['title']}]({r['link']}) — {r['category']}")
        lines.append("")

    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cat_order = [c for c, _ in CATEGORIES] + ["其他"]
    lines += ["## 按类别详情", ""]
    for cat in cat_order:
        if cat not in by_cat:
            continue
        crows = by_cat[cat]
        lines += [f"### {cat} ({len(crows)} 项)", "",
                  "| 时间 (UTC) | 公告 | 影响 |",
                  "|------|------|------|"]
        for r in crows:
            t = r["pub"].astimezone(dt.timezone.utc).strftime("%m-%d %H:%M")
            if r.get("backfill"):
                t += " ᴮ"
            title_md = r["title"].replace("|", "\\|")
            lines.append(f"| {t} | [{title_md}]({r['link']}) | {r['impact']} |")
        lines.append("")

    if prose:
        lines += prose + [""]

    out.write_text("\n".join(lines), encoding="utf-8")
    note = f", kept {len(carried)} carried, {len(prose)} prose lines" if (carried or prose) else ""
    if logged:
        note += f", logged {logged} backfill delay(s) to {DELAY_LOG.name}"
    if dirs_only:
        print(f"  dirs pages contributed {dirs_only} item(s) absent from RSS (eligible for backfill)", file=sys.stderr)
    print(f"wrote {out} ({len(rows)} items, {len(highs)} highs{note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
