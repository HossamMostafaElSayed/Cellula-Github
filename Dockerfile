FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code
COPY backend/ ./backend/

# Copy model weights and normalization parameters
COPY model.pth ./backend/saved_model/water_seg_model.pth
COPY backend/saved_model/norm_params.json ./backend/saved_model/norm_params.json

EXPOSE 8000

CMD ["python", "-m", "backend.app"]
