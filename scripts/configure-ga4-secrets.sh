#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <GA4_NUMERIC_PROPERTY_ID> <PATH_TO_SERVICE_ACCOUNT_JSON>"
  echo "Example: $0 458123456 ~/Downloads/ga4-reader.json"
  exit 1
fi

PROP_ID="$1"
KEY_FILE="$2"
REPO="XuejiFang/xuejifang.github.io"

if [[ ! "$PROP_ID" =~ ^[0-9]+$ ]]; then
  echo "Error: GA4_PROPERTY_ID must be numeric (find it in GA4 -> Admin -> Property Details, NOT G-TD4ME3DGEB)."
  exit 1
fi

if [ ! -f "$KEY_FILE" ]; then
  echo "Error: Service account JSON file not found: $KEY_FILE"
  exit 1
fi

gh variable set GA4_PROPERTY_ID --repo "$REPO" --body "$PROP_ID"
gh secret set GA4_SERVICE_ACCOUNT_JSON --repo "$REPO" < "$KEY_FILE"
echo "Configured GA4_PROPERTY_ID and GA4_SERVICE_ACCOUNT_JSON on $REPO."
echo "Triggering initial sync workflow..."
gh workflow run update-page-views.yml --repo "$REPO"
echo "Done! Check status with: gh run list --repo $REPO --workflow update-page-views.yml"
