FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app

# Copy requirements
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy project
COPY . .

# Make run script executable
RUN chmod +x run.sh

# Run full pipeline
CMD ["./run.sh"]

