# Water Segmentation Deployment

Deployment of water segmentation model using Flask (backend) and Flutter (frontend).

## Project Structure

```
├── backend/              # Flask REST API
│   ├── app.py           # Main Flask application
│   ├── export_model.py  # Model architecture definitions
│   ├── saved_model/     # Model weights and parameters
│   │   ├── water_seg_model.pth
│   │   └── norm_params.json
│   └── requirements.txt
├── flutter_app/         # Flutter desktop application
│   ├── lib/
│   │   ├── main.dart
│   │   ├── screens/home_screen.dart
│   │   └── services/api_service.dart
│   └── pubspec.yaml
├── model.pth           # Trained model weights
├── Dockerfile          # Docker configuration
└── water_segmentation.ipynb  # Training notebook
```

## Quick Start

### Option 1: Docker Compose (Easiest)

1. **Start the service:**
   ```bash
   docker-compose up -d
   ```

2. **Test the API:**
   ```bash
   curl http://localhost:8000/health
   ```

3. **Stop the service:**
   ```bash
   docker-compose down
   ```

### Option 2: Docker Build

1. **Build the Docker image:**
   ```bash
   docker build -t water-segmentation-api .
   ```

2. **Run the container:**
   ```bash
   docker run -p 8000:8000 water-segmentation-api
   ```

### Option 3: Local Development

#### Backend (Flask)

1. **Install Python dependencies:**
   ```bash
   pip install -r backend/requirements.txt
   ```

2. **Run the Flask server:**
   ```bash
   python -m backend.app
   ```

   Server will start at: http://127.0.0.1:8000

#### Frontend (Flutter)

1. **Install Flutter dependencies:**
   ```bash
   cd flutter_app
   flutter pub get
   ```

2. **Run the Flutter app:**
   ```bash
   flutter run -d windows
   ```

   > **Note:** Requires Visual Studio Build Tools with C++ desktop development workload.

## API Endpoints

- `GET /health` - Health check (returns model status)
- `POST /predict` - Returns binary mask as PNG image
- `POST /predict/overlay` - Returns overlay image with blue water regions
- `POST /predict/json` - Returns JSON with base64 images and statistics

### Example API Usage

```bash
# Get prediction mask
curl -X POST http://localhost:8000/predict \
  -F "file=@image.tif" \
  -F "threshold=0.5" \
  --output mask.png

# Get prediction with stats
curl -X POST http://localhost:8000/predict/json \
  -F "file=@image.tif" \
  -F "threshold=0.5"
```

## Model Training

To train a new model:

1. Open `water_segmentation.ipynb` in Jupyter
2. Run all training cells
3. Run the export cell at the bottom to save:
   - `backend/saved_model/water_seg_model.pth`
   - `backend/saved_model/norm_params.json`
4. Restart the backend to load the new model

## Requirements

### Backend
- Python 3.11+
- PyTorch 2.6.0+
- Flask 3.1.3
- See `backend/requirements.txt` for full list

### Frontend
- Flutter 3.41+
- Dart 3.11+
- Windows: Visual Studio Build Tools with C++ workload
- Web: Chrome browser

### Docker
- Docker Engine 20.10+

## Configuration

- **Backend Port:** 8000 (configurable in `backend/app.py`)
- **Image Size:** 128x128 pixels (configurable in model)
- **Input Format:** 12-band TIFF images
- **Output Format:** Binary masks or overlay images

## Deployment Notes

- The included `model.pth` is the trained segmentation model
- `norm_params.json` contains dataset normalization parameters (band min/max values)
- For production, consider using Gunicorn: `gunicorn -w 4 -b 0.0.0.0:8000 backend.app:app`
- Flutter app defaults to `http://localhost:8000` for API calls

## Troubleshooting

### Flutter Windows Build Issues

If you encounter "Visual Studio toolchain" errors:
1. Install Visual Studio Build Tools 2019+
2. Select "Desktop development with C++" workload
3. Run `flutter doctor -v` to verify setup

### Docker Build Issues

If model file is too large:
- Ensure `model.pth` is in the same directory as `Dockerfile`
- Check `.dockerignore` doesn't exclude model files

### Backend Model Loading Issues

If you see "WARNING: No model weights found":
- Ensure `backend/saved_model/water_seg_model.pth` exists
- Check file permissions
- Verify model was exported correctly from notebook
