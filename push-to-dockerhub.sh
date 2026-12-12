#!/usr/bin/env bash
# Build and push the InkyDocker image to Docker Hub
set -euo pipefail

if ! docker info >/dev/null 2>&1; then
  echo "Error: Docker is not running or not installed"
  exit 1
fi

DOCKER_USERNAME="${1:-}"
if [ -z "$DOCKER_USERNAME" ]; then
  read -r -p "Enter your Docker Hub username: " DOCKER_USERNAME
fi

IMAGE_TAG="${2:-}"
if [ -z "$IMAGE_TAG" ]; then
  read -r -p "Enter version tag (default: latest): " IMAGE_TAG
  IMAGE_TAG="${IMAGE_TAG:-latest}"
fi

GPU_ARG="${3:-}"
if [ -z "$GPU_ARG" ]; then
  read -r -p "Enable GPU support? (y/N): " GPU_SUPPORT
  if [[ "$GPU_SUPPORT" =~ ^[Yy]$ ]]; then
    USE_GPU=true
    TAG_SUFFIX="-gpu"
  else
    USE_GPU=false
    TAG_SUFFIX=""
  fi
elif [ "$GPU_ARG" = "gpu" ] || [ "$GPU_ARG" = "true" ]; then
  USE_GPU=true
  TAG_SUFFIX="-gpu"
else
  USE_GPU=false
  TAG_SUFFIX=""
fi

IMAGE_REF="${DOCKER_USERNAME}/inkydocker:${IMAGE_TAG}${TAG_SUFFIX}"
echo "Building and pushing ${IMAGE_REF} (USE_GPU=${USE_GPU})"

DOCKER_USERNAME="$DOCKER_USERNAME" \
IMAGE_TAG="$IMAGE_TAG" \
USE_GPU="$USE_GPU" IMAGE_SUFFIX="$TAG_SUFFIX" \
  docker compose build

echo "Logging in to Docker Hub..."
docker login

echo "Pushing ${IMAGE_REF}..."
docker push "$IMAGE_REF"

if [ "$IMAGE_TAG" != "latest" ]; then
  LATEST_REF="${DOCKER_USERNAME}/inkydocker:latest${TAG_SUFFIX}"
  echo "Also tagging and pushing ${LATEST_REF}..."
  docker tag "$IMAGE_REF" "$LATEST_REF"
  docker push "$LATEST_REF"
fi

echo "Done!"
