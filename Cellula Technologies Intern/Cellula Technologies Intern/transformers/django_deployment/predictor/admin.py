from django.contrib import admin
from .models import PredictionRequest


@admin.register(PredictionRequest)
class PredictionRequestAdmin(admin.ModelAdmin):
    list_display = ['created_at', 'prediction_label', 'confidence', 'processing_time_ms']
    list_filter = ['created_at', 'prediction_label']
    search_fields = ['image_file', 'video_file']
    readonly_fields = ['created_at', 'prediction_label', 'confidence', 'all_probabilities', 'processing_time_ms']
