# Video Theft Classification - Django REST API Deployment

A production-ready Django REST API that serves your trained video theft classification model via HTTP endpoints.

## Features

- ✓ GPU-accelerated inference (CUDA support)
- ✓ Automatic Mixed Precision (AMP) for faster predictions
- ✓ RESTful API with file upload support
- ✓ Prediction audit trail (all requests stored in SQLite)
- ✓ Health check endpoint
- ✓ Comprehensive error handling
- ✓ Django admin interface for monitoring

## Quick Start

### 1. Setup Environment

```bash
cd django_deployment
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Initialize Database

```bash
python manage.py migrate
python manage.py createsuperuser  # Create admin user
```

### 4. Verify Model Paths

Edit `config/settings.py` and ensure:
- `MODEL_PATH` points to your `best.pt` checkpoint
- `LABEL_MAP_PATH` points to your `label_map.json`

**Current paths:**
- Model: `../outputs_pretrained_cnn3d_ipynb/best.pt`
- Labels: `../manifests/label_map.json`

### 5. Run Development Server

```bash
python manage.py runserver 0.0.0.0:8000
```

Server will be available at: `http://localhost:8000`

## API Endpoints

### Health Check
```
GET /api/health/
Response: {"status": "healthy", "model_name": "pretrained_cnn3d_theft_classifier"}
```

### Make Prediction (File Upload)
```
POST /api/predictions/predict/
Content-Type: multipart/form-data

file: <image_file.jpg>

Response:
{
    "prediction": "shop lifters",
    "confidence": 0.9974,
    "probabilities": {
        "shop lifters": 0.9974,
        "non shop lifters": 0.0026
    },
    "processing_time_ms": 145.23
}
```

### Make Prediction (Local File Path)
```
POST /api/predictions/predict/
Content-Type: application/json

{
    "file_path": "/path/to/image.jpg"
}
```

### List All Predictions
```
GET /api/predictions/
Response: List of all prediction requests with pagination
```

### Get Single Prediction
```
GET /api/predictions/{id}/
```

## Admin Interface

Access at: `http://localhost:8000/admin`
- View all predictions
- Filter by date and class
- Monitor model performance

## Testing with cURL

```bash
# Health check
curl http://localhost:8000/api/health/

# Upload image for prediction
curl -X POST \
  -F "file=@path/to/image.jpg" \
  http://localhost:8000/api/predictions/predict/

# Use local file
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"file_path": "/path/to/image.jpg"}' \
  http://localhost:8000/api/predictions/predict/

# List predictions
curl http://localhost:8000/api/predictions/
```

## Production Deployment

### Using Gunicorn

```bash
pip install gunicorn
gunicorn config.wsgi:application --bind 0.0.0.0:8000 --workers 4
```

### Using Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["gunicorn", "config.wsgi:application", "--bind", "0.0.0.0:8000"]
```

## Performance Notes

- **GPU Inference**: Uses CUDA when available; falls back to CPU
- **AMP**: Reduces memory usage and increases speed on GPU
- **Batch Size**: Currently set to 1 for single predictions; modify in `settings.py` for batch processing
- **Typical latency**: 150-300ms on RTX 5060 Ti GPU

## Security Checklist

- [ ] Change `SECRET_KEY` in `settings.py` for production
- [ ] Set `DEBUG = False` in production
- [ ] Update `ALLOWED_HOSTS` with your domain
- [ ] Use environment variables for sensitive settings
- [ ] Enable HTTPS/SSL
- [ ] Set up authentication/API keys if needed
- [ ] Use a production database (PostgreSQL) instead of SQLite

## Troubleshooting

**Model Not Loading:**
```
Check that MODEL_PATH and LABEL_MAP_PATH exist
Verify PyTorch and CUDA are properly installed
```

**Slow Predictions:**
```
Ensure CUDA is enabled: Check with: python -c "import torch; print(torch.cuda.is_available())"
Check GPU memory usage: nvidia-smi
```

**Port Already in Use:**
```
python manage.py runserver 0.0.0.0:8001  # Use different port
```

## License

This project uses your trained video theft classification model.
