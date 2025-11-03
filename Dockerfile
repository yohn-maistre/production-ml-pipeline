# --- STAGE 1: Builder ---
# This stage installs dependencies into a virtual environment using uv, a fast installer.
FROM python:3.9-slim as builder

# Install uv
RUN pip install uv

# Create a virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy the minimal requirements and install them into the venv
COPY requirements-deploy.txt .
RUN uv pip install --no-cache-dir -r requirements-deploy.txt

# --- STAGE 2: Final Image ---
# This stage creates the final, lean production image.
FROM python:3.9-slim

# Set the working directory
WORKDIR /app

# Copy the virtual environment from the builder stage
COPY --from=builder /opt/venv /opt/venv

# Copy only the necessary artifacts for serving
COPY app.py .
COPY artifacts/preprocessor.joblib ./artifacts/
COPY artifacts/catboost_final.onnx ./artifacts/

# Set the PATH to use the virtual environment
ENV PATH="/opt/venv/bin:$PATH"

# Expose the port the app runs on
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
