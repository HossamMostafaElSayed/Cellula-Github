from rest_framework import viewsets, status, permissions
from rest_framework.decorators import action
from rest_framework.response import Response
from rest_framework.views import APIView
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import tempfile
from pathlib import Path

from .models import PredictionRequest
from .serializers import (
    PredictionRequestSerializer,
    PredictionInputSerializer,
    PredictionOutputSerializer
)
from .model_manager import ModelManager


class HealthCheckView(APIView):
    """Health check endpoint"""
    def get(self, request):
        return Response({
            'status': 'healthy',
            'model_name': 'pretrained_cnn3d_theft_classifier',
        })


class PredictionViewSet(viewsets.ModelViewSet):
    """
    API endpoint for video theft classification predictions
    
    Endpoints:
    - POST /api/predictions/predict/ - Make a prediction from an image/frame
    - GET /api/predictions/ - List all predictions
    - GET /api/predictions/{id}/ - Get a specific prediction
    """
    queryset = PredictionRequest.objects.all()
    serializer_class = PredictionRequestSerializer
    permission_classes = [permissions.AllowAny]

    def get_serializer_class(self):
        if self.action == 'predict':
            return PredictionInputSerializer
        return super().get_serializer_class()

    @action(detail=False, methods=['get', 'post'], serializer_class=PredictionInputSerializer)
    def predict(self, request):
        """
        Make a prediction from an uploaded image or local file path.
        
        Request format:
        - multipart/form-data: Send 'file' parameter with image
        - application/json: Send 'file_path' with path to image on server
        
        Response format:
        {
            "prediction": "shop lifters",
            "confidence": 0.9974,
            "probabilities": {
                "shop lifters": 0.9974,
                "non shop lifters": 0.0026
            },
            "processing_time_ms": 145.23
        }
        """
        if request.method == 'GET':
            return Response({
                'message': 'Use POST to submit an image for prediction.',
                'supported_inputs': {
                    'multipart/form-data': 'file',
                    'application/json': 'file_path',
                },
                'example': {
                    'file_path': 'C:/path/to/image.jpg'
                }
            }, status=status.HTTP_200_OK)

        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        try:
            # Get image path
            if serializer.validated_data.get('file'):
                # Handle file upload
                uploaded_file = serializer.validated_data['file']
                
                # Save to temp location
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                    for chunk in uploaded_file.chunks():
                        tmp.write(chunk)
                    image_path = tmp.name
            else:
                # Use provided file path
                image_path = serializer.validated_data['file_path']

            # Perform inference
            model_manager = ModelManager()
            model_manager.initialize()
            
            prediction, confidence, probabilities, processing_time_ms = (
                model_manager.predict_from_image(image_path)
            )

            # Save prediction to database
            PredictionRequest.objects.create(
                image_file=str(image_path),
                prediction_label=prediction,
                confidence=confidence,
                all_probabilities=probabilities,
                processing_time_ms=processing_time_ms,
            )

            # Return result
            result = {
                'prediction': prediction,
                'confidence': confidence,
                'probabilities': probabilities,
                'processing_time_ms': processing_time_ms,
            }

            output_serializer = PredictionOutputSerializer(result)
            return Response(output_serializer.data, status=status.HTTP_200_OK)

        except FileNotFoundError as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_404_NOT_FOUND
            )
        except Exception as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
