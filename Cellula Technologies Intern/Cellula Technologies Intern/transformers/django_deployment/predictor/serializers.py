from rest_framework import serializers
from .models import PredictionRequest


class PredictionRequestSerializer(serializers.ModelSerializer):
    class Meta:
        model = PredictionRequest
        fields = ['id', 'created_at', 'image_file', 'video_file', 'prediction_label', 
                  'confidence', 'all_probabilities', 'processing_time_ms']
        read_only_fields = ['id', 'created_at', 'prediction_label', 'confidence', 
                           'all_probabilities', 'processing_time_ms']


class PredictionInputSerializer(serializers.Serializer):
    """Serializer for prediction input (supports file upload or URL)"""
    file = serializers.FileField(required=False, allow_null=True)
    file_path = serializers.CharField(required=False, allow_blank=True)
    
    def validate(self, data):
        if not data.get('file') and not data.get('file_path'):
            raise serializers.ValidationError(
                'Either "file" (multipart upload) or "file_path" (local path) is required.'
            )
        return data


class PredictionOutputSerializer(serializers.Serializer):
    """Serializer for prediction output"""
    prediction = serializers.CharField()
    confidence = serializers.FloatField()
    probabilities = serializers.DictField()
    processing_time_ms = serializers.FloatField()
