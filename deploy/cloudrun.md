# Deploying to Google Cloud Run

## 1. Build Container
```bash
export PROJECT_ID=$(gcloud config get-value project)
export IMAGE=gcr.io/$PROJECT_ID/inference-service

docker build -t $IMAGE -f docker/Dockerfile .
docker push $IMAGE
```

## 2. Deploy on CPU (Standard)
Cloud Run automatically scales down to zero.

```bash
gcloud run deploy inference-service-cpu \
  --image $IMAGE \
  --platform managed \
  --region us-central1 \
  --memory 4Gi \
  --cpu 2 \
  --allow-unauthenticated
```
**Configuration:**
- Backend defaults to `pytorch` (CPU).
- Use `ONNX` backend by setting env var `MODEL_PATH=...` if you have custom models, or ensuring ONNX file is present. 

## 3. Deploy on GPU (Sidecar / Preview)
Cloud Run now supports GPUs in preview.

```bash
gcloud run deploy inference-service-gpu \
  --image $IMAGE \
  --platform managed \
  --region us-central1 \
  --memory 8Gi \
  --cpu 4 \
  --no-cpu-throttling \
  --gpu 1 \
  --gpu-type nvidia-l4 \
  --allow-unauthenticated
```
**Note:** Ensure your project has GPU quota in the region.
