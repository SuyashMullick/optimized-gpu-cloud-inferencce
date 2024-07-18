# Deploying to Compute Engine (GCE) with GPU

## 1. Create VM
Create a VM with NVIDIA T4 or L4 GPU. Use the Deep Learning Image for convenience (has drivers installed).

```bash
gcloud compute instances create inference-gpu-vm \
    --project=$PROJECT_ID \
    --zone=us-central1-a \
    --machine-type=n1-standard-4 \
    --accelerator=type=nvidia-tesla-t4,count=1 \
    --image-family=common-cu121-ubuntu-2204 \
    --image-project=deeplearning-platform-release \
    --maintenance-policy=TERMINATE \
    --scopes=cloud-platform
```

## 2. Setup
SSH into the VM:
```bash
gcloud compute ssh inference-gpu-vm
```

Check NVIDIA drivers:
```bash
nvidia-smi
```

## 3. Run Container
Pull and run with GPU support:

```bash
# Authenticate docker
gcloud auth configure-docker

docker run -d --rm \
  --name inference-service \
  --gpus all \
  -p 8000:8000 \
  gcr.io/$PROJECT_ID/inference-service
```

## 4. Test
```bash
curl -X POST -F "file=@bus.jpg" \
  "http://localhost:8000/infer?backend=tensorrt&device=cuda"
```
