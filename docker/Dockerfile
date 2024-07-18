FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Install System Dependencies
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set python3.11 as python
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Workdir
WORKDIR /app

# Copy project
COPY pyproject.toml .
# Install dependencies
# We install torch extra index for cu121 if needed, but standard pip often works for cu12
RUN pip install --upgrade pip
# Install build deps
RUN pip install setuptools wheel

# Copy source
COPY src/ src/
COPY README.md .

# Install package
RUN pip install .

# Copy model assets if present (optional, usually mounted or downloaded)
# We can pre-download the model for convenience
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Expose
EXPOSE 8000

# Command
CMD ["uvicorn", "src.inference_service.api:app", "--host", "0.0.0.0", "--port", "8000"]
