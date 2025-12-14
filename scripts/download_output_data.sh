#!/bin/bash
# Script to download simulation output files from GitHub Release using curl

OWNER="GiuseppeRudi"
REPO="lavaflows-sciara-gpu"
RELEASE_TAG="v2.0"
TARGET_DIR="../data/simulation_outputs"

mkdir -p "$TARGET_DIR"

API_URL="https://api.github.com/repos/$OWNER/$REPO/releases/tags/$RELEASE_TAG"

# Extract download URLs
ASSET_URLS=$(curl -s -H "Accept: application/vnd.github.v3+json" $API_URL | jq -r '.assets[].browser_download_url')

# Check if any URL was found
if [ -z "$ASSET_URLS" ]; then
    echo "No assets found. Check the release tag or network connection."
    exit 1
fi

# Download each asset
for url in $ASSET_URLS; do
    echo "Downloading $url ..."
    curl -L -o "$TARGET_DIR/$(basename $url)" "$url"
done

echo "Download completed. Files are in $TARGET_DIR"
